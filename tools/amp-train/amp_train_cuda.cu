#ifdef AMP_TRAIN_HAS_CUDA

#include "amp_train_internal.h"

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "ggml-ai4.h"
#include "ggml-ai65nl.h"
#include "ggml-ai8h-impl.h"
#include "ggml-aif175.h"
#include "ggml-aif25.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ait.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace {

// RAII device guard so PyTorch's active CUDA device is never clobbered.
struct CudaDeviceGuard {
    int  prev_dev = -1;
    bool active   = false;

    explicit CudaDeviceGuard(int target_dev) {
        if (cudaGetDevice(&prev_dev) == cudaSuccess) {
            if (target_dev < 0 || prev_dev == target_dev) {
                active = true;
            } else if (cudaSetDevice(target_dev) == cudaSuccess) {
                active = true;
            }
        }
    }
    ~CudaDeviceGuard() {
        if (prev_dev >= 0) {
            (void) cudaSetDevice(prev_dev);
        }
    }
};

// Per-(thread, device) cuBLAS handle cache; intentionally retained at process exit to avoid CUDA teardown hangs.
cublasHandle_t get_thread_cublas_handle(int device_id) {
    static thread_local auto * cache = new std::unordered_map<int, cublasHandle_t>();
    auto it = cache->find(device_id);
    if (it != cache->end()) {
        return it->second;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        return nullptr;
    }
    (*cache)[device_id] = h;
    return h;
}

__device__ __constant__ uint32_t d_ai4_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

__device__ __constant__ int8_t d_ait2p_tab[2048] = AIT2P_TAB_INIT;

__device__ __constant__ uint8_t d_ai65nl_mag45[45] = {
     1,  3,  5,  7,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
    30, 32, 34, 36, 38, 40, 42, 44, 47, 49, 51, 54, 56, 59, 61,
    64, 67, 70, 73, 76, 79, 82, 86, 90, 94, 98, 103, 108, 114, 121
};

__device__ __constant__ uint8_t d_ai65nl_bonus11[11] = {
    4, 11, 19, 27, 35, 43, 55, 62, 75, 88, 105
};

// Doubled E2M1 table matching ggml-common.h kvalues_fp4 / kvalues_mxfp4.
__device__ __constant__ int8_t d_kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

// Bit-exact match to ggml_e8m0_to_fp32_half (0.5 * 2^(x-127), FTZ-safe for x=0/1).
__device__ __forceinline__ float dev_e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((uint32_t) (x - 1u) << 23);
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

template <typename T>
__device__ __forceinline__ T cast_from_f32(float v);

template <>
__device__ __forceinline__ float cast_from_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ half cast_from_f32<half>(float v) { return __float2half_rn(v); }

template <>
__device__ __forceinline__ __nv_bfloat16 cast_from_f32<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <typename T>
__device__ __forceinline__ float cast_to_f32(T v);

template <>
__device__ __forceinline__ float cast_to_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ float cast_to_f32<half>(half v) { return __half2float(v); }

template <>
__device__ __forceinline__ float cast_to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float dev_h2f(uint16_t bits) {
    half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ uint32_t dev_load_u32_unaligned(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

__device__ __forceinline__ uint16_t dev_load_u16_unaligned(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

__device__ __forceinline__ int dev_sign_neg(int i) {
    return (int) ((d_ai4_sign_bits[i >> 5] >> (i & 31)) & 1u);
}

__device__ __forceinline__ int dev_aik_level_c(uint32_t state, uint32_t C) {
    const uint32_t x = state * C;
    const int b = (int) (x & 255u) + (int) ((x >> 8) & 255u) + (int) ((x >> 16) & 255u) + (int) (x >> 24);
    return ((b + 2) >> 2) - 128;
}

__device__ __forceinline__ int dev_ait2p_entry(uint32_t w) {
    return (int) (((w * (w + 1u)) >> 10) & 1023u);
}

// ---- FWHT kernel (supports rb = 128 or 256, forward Q or inverse Q^T, in-place or out-of-place) ----
template <typename src_t, typename dst_t>
__global__ void k_amp_fwht_rows(
    const src_t * __restrict__ src,
    dst_t * __restrict__ dst,
    int64_t N,
    int64_t K,
    int32_t rb,
    int32_t inverse) {
    const int64_t blocks_per_row = K / rb;
    const int64_t bidx = (int64_t) blockIdx.x;
    const int64_t row  = bidx / blocks_per_row;
    const int64_t blk  = bidx % blocks_per_row;
    if (row >= N) {
        return;
    }

    __shared__ float sm[256];
    const int tid = (int) threadIdx.x; // 0..rb-1
    const int64_t off = row * K + blk * rb + tid;

    float v = cast_to_f32<src_t>(src[off]);
    if (!inverse && dev_sign_neg(tid)) {
        v = -v;
    }
    sm[tid] = v;
    __syncthreads();

    for (int h = 1; h < rb; h <<= 1) {
        const int pair = tid ^ h;
        const float a = sm[tid];
        const float b = sm[pair];
        const float res = (tid < pair) ? (a + b) : (b - a);
        __syncthreads();
        sm[tid] = res;
        __syncthreads();
    }

    const float norm = (rb == 256) ? (1.0f / 16.0f) : 0.08838834764831845f;
    float out_v = sm[tid] * norm;
    if (inverse && dev_sign_neg(tid)) {
        out_v = -out_v;
    }
    dst[off] = cast_from_f32<dst_t>(out_v);
}

// ---- Elementwise cast kernel (flat or strided submatrix) ----
template <typename src_t, typename dst_t>
__global__ void k_amp_cast_2d(
    const src_t * __restrict__ src,
    int64_t src_ld,
    dst_t * __restrict__ dst,
    int64_t dst_ld,
    int64_t rows,
    int64_t cols) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = rows * cols;
    if (idx >= total) {
        return;
    }
    const int64_t r = idx / cols;
    const int64_t c = idx % cols;
    dst[r * dst_ld + c] = cast_from_f32<dst_t>(cast_to_f32<src_t>(src[r * src_ld + c]));
}

// ---- AI+ Unit (AIT2_U..AIT5_U, AIT2P_U) rotated-basis CUDA dequantizer ----
template <typename dst_t>
__global__ void k_dequant_ai4_unit_rot(
    const uint8_t * __restrict__ slice_base,
    dst_t * __restrict__ dst,
    int64_t K,
    int64_t g0,
    int64_t ng,
    int k,
    uint32_t C) {
    const int64_t nu = K / AI4U_UK;
    const int64_t total_units = ng * nu;
    const int64_t uid = (int64_t) blockIdx.x;
    if (uid >= total_units) {
        return;
    }
    const int64_t ig = uid / nu;
    const int64_t u  = uid % nu;
    const int64_t g  = g0 + ig;
    const int ub = AI4U_UNIT_BYTES(k);
    const int tw = AIK_TILE_WORDS(k);
    const size_t sb = (size_t) nu * (size_t) ub;
    const uint8_t * blk = slice_base + (size_t) g * sb + (size_t) u * (size_t) ub;
    const uint16_t * dh = (const uint16_t *) blk;
    const uint32_t * wd_base = (const uint32_t *) (blk + AI4U_SCALE_BYTES);

    // 256 threads decode 16 rows x 128 cols = 2048 weights (8 weights/thread)
    for (int idx = (int) threadIdx.x; idx < 2048; idx += (int) blockDim.x) {
        const int ct = idx >> 7;        // 0..15 (8-col tile)
        const int n  = idx & 127;       // 0..127 (row*8 + col)
        const int r  = n >> 3;          // 0..15
        const int kk = ct * 8 + (n & 7);
        const uint32_t * wd = wd_base + ct * tw;
        int lev = 0;
        if (C == 0u) {
            const int p = n >> 1;
            const int nb = AI4_TILE * 2;
            const int nw = 8;
            int b0 = 4 * p + 4 - 20;
            if (b0 < 0) b0 += nb;
            const int w = b0 >> 5, sh = b0 & 31;
            const uint64_t c = ((uint64_t) wd[w] << 32) | wd[(w + 1) % nw];
            const uint32_t win = (uint32_t) ((c >> (44 - sh)) & 0xFFFFFu);
            lev = (int) d_ait2p_tab[2 * dev_ait2p_entry(win) + (n & 1)];
        } else {
            const int nb = AI4_TILE * k;
            const int nw = 4 * k;
            int b0 = k * n + k - 16;
            if (b0 < 0) b0 += nb;
            const int w = b0 >> 5, sh = b0 & 31;
            const uint64_t c = ((uint64_t) wd[w] << 32) | wd[(w + 1) % nw];
            const uint32_t st = (uint32_t) ((c >> (48 - sh)) & 0xFFFFu);
            lev = dev_aik_level_c(st, C);
        }
        const float val = dev_h2f(dh[r]) * (float) lev;
        dst[(ig * 16 + r) * K + u * 128 + kk] = cast_from_f32<dst_t>(val);
    }
}

// ---- AI+ Unit v2 (AITk_U2 / AITk_U2_512) rotated-basis CUDA dequantizer ----
template <typename dst_t>
__global__ void k_dequant_ai4_v2_rot(
    const uint8_t * __restrict__ slice_base,
    dst_t * __restrict__ dst,
    int64_t K,
    int64_t g0,
    int64_t ng,
    int k,
    uint32_t C,
    int units_per_blk) {
    const int64_t bk = (int64_t) units_per_blk * AI4U_UK;
    const int64_t nblk = K / bk;
    const int64_t total_chunks = ng * nblk * units_per_blk;
    const int64_t cid = (int64_t) blockIdx.x;
    if (cid >= total_chunks) {
        return;
    }
    const int64_t u_in_blk = cid % units_per_blk;
    const int64_t tmp = cid / units_per_blk;
    const int64_t b = tmp % nblk;
    const int64_t ig = tmp / nblk;
    const int64_t g = g0 + ig;

    const size_t blk_b = (size_t) AI4V2_BLOCK_BYTES_N(k, units_per_blk);
    const size_t sb = (size_t) nblk * blk_b;
    const uint8_t * blk = slice_base + (size_t) g * sb + (size_t) b * blk_b;
    const uint16_t * dh = (const uint16_t *) blk;
    const uint32_t * wd_base = (const uint32_t *) (blk + AI4U_SCALE_BYTES + (size_t) u_in_blk * 16u * (size_t) AI4U_TILE_BYTES(k));
    const int tw = AIK_TILE_WORDS(k);
    const int nb = AI4_TILE * k;
    const int nw = 4 * k;

    for (int idx = (int) threadIdx.x; idx < 2048; idx += (int) blockDim.x) {
        const int ct = idx >> 7;
        const int n  = idx & 127;
        const int r  = n >> 3;
        const int kk = ct * 8 + (n & 7);
        const uint32_t * wd = wd_base + ct * tw;
        int b0 = k * n + k - 16;
        if (b0 < 0) b0 += nb;
        const int w = b0 >> 5, sh = b0 & 31;
        const uint64_t c = ((uint64_t) wd[w] << 32) | wd[(w + 1) % nw];
        const uint32_t st = (uint32_t) ((c >> (48 - sh)) & 0xFFFFu);
        const float val = dev_h2f(dh[r]) * (float) dev_aik_level_c(st, C);
        dst[(ig * 16 + r) * K + b * bk + u_in_blk * 128 + kk] = cast_from_f32<dst_t>(val);
    }
}

// ---- AI+ Tile (AIT2/3/4/2P) rotated-basis CUDA dequantizer ----
template <typename dst_t>
__global__ void k_dequant_ait_rot(
    const uint8_t * __restrict__ slice_base,
    dst_t * __restrict__ dst,
    int64_t K,
    int64_t row_start,
    int64_t row_count,
    int k,
    int code) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = row_count * K;
    if (idx >= total) {
        return;
    }
    const int64_t dr   = idx / K;
    const int64_t kcol = idx % K;
    const int64_t m    = row_start + dr;
    const int64_t S    = K / AIT_KS;
    const int64_t rt   = m / AIT_TR;
    const int64_t ks   = kcol / AIT_KS;
    const int rr = (int) (m % AIT_TR);
    const int kk = (int) (kcol % AIT_KS);
    const int t  = kk >> 3;
    const int c  = kk & 7;
    const int u  = rr >> 4;
    const int h8 = (rr & 15) >> 3;
    const int g  = rr & 7;
    const int q  = c >> 1;
    const int ce = c & 1;
    const int l  = 4 * g + q;
    const int j  = 4 * u + 2 * h8 + ce;
    const int n  = 8 * l + j;

    const int64_t chunk_b = AIT_CHUNK_BYTES(k);
    const uint8_t * group = slice_base + (rt * S + ks) * chunk_b + (int64_t) (t >> 2) * 128 * k;
    const int gi = t & 3;

    int lev = 0;
    if (code == 1) {
        int pos = (4 * (n >> 1)) % 512;
        const int wi = pos >> 5, sh = pos & 31;
        const uint32_t lo = dev_load_u32_unaligned(group + 16 * wi + 4 * gi);
        const uint32_t hi = dev_load_u32_unaligned(group + 16 * ((wi + 1) & 15) + 4 * gi);
        const uint32_t v  = sh ? ((lo >> sh) | (hi << (32 - sh))) : lo;
        lev = (int) d_ait2p_tab[2 * dev_ait2p_entry(v) + ce];
    } else {
        const int nbits = 256 * k;
        const int nw = 8 * k;
        const int pos = (n * k) % nbits;
        const int wi = pos >> 5, sh = pos & 31;
        const uint32_t lo = dev_load_u32_unaligned(group + 16 * wi + 4 * gi);
        const uint32_t hi = dev_load_u32_unaligned(group + 16 * ((wi + 1) % nw) + 4 * gi);
        const uint32_t st = (sh ? ((lo >> sh) | (hi << (32 - sh))) : lo) & 0xFFFFu;
        const uint32_t mul = (k == 2) ? AIT_MUL_2 : (k == 3) ? AIT_MUL_3 : AIT_MUL_4;
        lev = dev_aik_level_c(st, mul);
    }

    const int64_t rs_ks = 2 * (kcol / AIT_KB) + rr / 16;
    const uint16_t rsh = dev_load_u16_unaligned(
        slice_base + (rt * S + rs_ks) * chunk_b + AIT_TRELLIS_BYTES(k) + 2 * (rr & 15));
    const int64_t cs_rt = kk >> 4;
    const uint16_t csh = dev_load_u16_unaligned(
        slice_base + (cs_rt * S + ks) * chunk_b + AIT_TRELLIS_BYTES(k) + 32 + 2 * (kk & 15));

    const float val = (float) lev * dev_h2f(rsh) * dev_h2f(csh) * AIT_LSC;
    dst[idx] = cast_from_f32<dst_t>(val);
}

// ---- AIF25 (AIF25_U / AIF25_U2 / AIF25_U2_512) rotated-basis CUDA dequantizer ----
template <typename dst_t>
__global__ void k_dequant_aif25_rot(
    const uint8_t * __restrict__ slice_base,
    dst_t * __restrict__ dst,
    int64_t K,
    int64_t g0,
    int64_t ng,
    int chunks_per_scale) {
    const int64_t nu = K / 128;
    const int64_t uid = (int64_t) blockIdx.x;
    if (uid >= ng * nu) {
        return;
    }
    const int64_t ig = uid / nu;
    const int64_t u  = uid % nu;
    const int64_t g  = g0 + ig;

    const size_t blk_b = (size_t) (32 + chunks_per_scale * 640);
    const size_t sb = (size_t) (nu / chunks_per_scale) * blk_b;
    const uint8_t * slab  = slice_base + (size_t) g * sb;
    const uint8_t * block = slab + (size_t) (u / chunks_per_scale) * blk_b;
    const uint8_t * tiles = block + 32 + (size_t) (u % chunks_per_scale) * 640;

    // 256 threads = 16 tiles x 16 rows
    const int tid = (int) threadIdx.x;
    const int tile = tid >> 4;
    const int r    = tid & 15;
    const float sc = dev_h2f(dev_load_u16_unaligned(block + 2 * r));
    const uint8_t * packed = tiles + tile * 40;

    const int begin = (20 * (r + 1) + 320 - 31) % 320;
    const int word = begin / 32, shift = begin % 32;
    const uint32_t hi = dev_load_u32_unaligned(packed + 4 * word);
    uint32_t states = 0;
    if (shift <= 1) {
        states = (hi >> (1 - shift)) & 0x7FFFFFFFu;
    } else {
        const uint32_t lo = dev_load_u32_unaligned(packed + 4 * ((word + 1) % 10));
        states = ((hi << (shift - 1)) | (lo >> (33 - shift))) & 0x7FFFFFFFu;
    }

    const uint32_t mul2 = (uint32_t) ((uint64_t) AIF25_MUL * AIF25_MUL);
    dst_t * row_out = dst + (ig * 16 + r) * K + u * 128 + 8 * tile;
    for (int p = 0; p < 4; ++p) {
        const uint32_t st = (states >> (15 - 5 * p)) & 0xFFFFu;
        row_out[2 * p]     = cast_from_f32<dst_t>(sc * (float) dev_aik_level_c(st, AIF25_MUL));
        row_out[2 * p + 1] = cast_from_f32<dst_t>(sc * (float) dev_aik_level_c(st, mul2));
    }
}

// ---- AIF175_U2 rotated-basis CUDA dequantizer ----
template <typename dst_t>
__global__ void k_dequant_aif175_rot(
    const uint8_t * __restrict__ slice_base,
    dst_t * __restrict__ dst,
    int64_t K,
    int64_t g0,
    int64_t ng) {
    const int64_t nb = K / 512;
    const int64_t bid = (int64_t) blockIdx.x;
    if (bid >= ng * nb) {
        return;
    }
    const int64_t ig = bid / nb;
    const int64_t b  = bid % nb;
    const int64_t g  = g0 + ig;
    const size_t sb = (size_t) nb * (size_t) AIF175_BLOCK_BYTES;
    const uint8_t * block = slice_base + (size_t) g * sb + (size_t) b * AIF175_BLOCK_BYTES;

    // 256 threads iterate over 64 tiles x 16 rows = 1024 (tile, row) pairs
    const uint32_t mul2 = (uint32_t) ((uint64_t) AIF175_MUL * AIF175_MUL);
    for (int idx = (int) threadIdx.x; idx < 1024; idx += (int) blockDim.x) {
        const int tile = idx >> 4;
        const int r    = idx & 15;
        const float sc = dev_h2f(dev_load_u16_unaligned(block + 2 * r));
        dst_t * row_out = dst + (ig * 16 + r) * K + b * 512 + 8 * tile;
        if (sc == 0.0f) {
            for (int k = 0; k < 8; ++k) row_out[k] = cast_from_f32<dst_t>(0.0f);
            continue;
        }
        const uint8_t * packed = block + 32 + tile * AIF175_TILE_BYTES;
        const int begin = (14 * (r + 1) + 224 - 27) % 224;
        const int word = begin / 32, shift = begin % 32;
        const uint32_t hi = dev_load_u32_unaligned(packed + 4 * word);
        uint32_t states = 0;
        if (shift <= 5) {
            states = (hi >> (5 - shift)) & 0x7FFFFFFu;
        } else {
            const uint32_t lo = dev_load_u32_unaligned(packed + 4 * ((word + 1) % 7));
            states = ((hi << (shift - 5)) | (lo >> (37 - shift))) & 0x7FFFFFFu;
        }
        for (int p = 0; p < 4; ++p) {
            const int sh = 11 - 7 * (p / 2) - 4 * (p % 2);
            const uint32_t st = (states >> sh) & 0xFFFFu;
            row_out[2 * p]     = cast_from_f32<dst_t>(sc * (float) dev_aik_level_c(st, AIF175_MUL));
            row_out[2 * p + 1] = cast_from_f32<dst_t>(sc * (float) dev_aik_level_c(st, mul2));
        }
    }
}

// ---- AI65NL rotated-basis CUDA dequantizer ----
template <typename dst_t>
__global__ void k_dequant_ai65nl_rot(
    const uint8_t * __restrict__ slice_base,
    dst_t * __restrict__ dst,
    int64_t K,
    int64_t g0,
    int64_t ng) {
    const int64_t nk = K / AI65NL_SPAN;
    const int64_t uid = (int64_t) blockIdx.x;
    if (uid >= ng * nk) {
        return;
    }
    const int64_t ig = uid / nk;
    const int64_t u  = uid % nk;
    const int64_t g  = g0 + ig;
    const size_t sb = (size_t) nk * AI65NL_UNIT_BYTES;
    const uint8_t * unit = slice_base + (size_t) g * sb + (size_t) u * AI65NL_UNIT_BYTES;
    const size_t d_off = ((u & 1) == 0) ? (size_t) (2 * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS * 4) : 0u;
    const size_t w_off = ((u & 1) == 0) ? 0u : 32u;
    const uint16_t * dh = (const uint16_t *) (unit + d_off);
    const uint32_t * words = (const uint32_t *) (unit + w_off);

    // 256 threads decode 16 rows x 2 halves x 32 pairs = 1024 pairs
    for (int idx = (int) threadIdx.x; idx < 1024; idx += (int) blockDim.x) {
        const int r = idx >> 6;
        const int h = (idx >> 5) & 1;
        const int p = idx & 31;
        const float dr = dev_h2f(dh[r]);
        const uint32_t * hw = words + h * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r;
        const int bpos = p * 13;
        const int wi = bpos >> 5;
        const int sh = bpos & 31;
        uint32_t code = hw[wi * AI65NL_SLAB_ROWS] >> sh;
        if (sh + 13 > 32) {
            code |= hw[(wi + 1) * AI65NL_SLAB_ROWS] << (32 - sh);
        }
        code &= 0x1FFFu;
        const uint32_t u11 = code & 0x7FFu;
        int a0 = 0, a1 = 0;
        if (u11 < 2025u) {
            const uint32_t m1 = u11 / 45u;
            const uint32_t m0 = u11 - m1 * 45u;
            a0 = (int) d_ai65nl_mag45[m0];
            a1 = (int) d_ai65nl_mag45[m1];
        } else if (u11 < 2036u) {
            a0 = AI65NL_BONUS_HI;
            a1 = (int) d_ai65nl_bonus11[u11 - 2025u];
        } else if (u11 < 2047u) {
            a0 = (int) d_ai65nl_bonus11[u11 - 2036u];
            a1 = AI65NL_BONUS_HI;
        } else {
            a0 = AI65NL_BONUS_HI;
            a1 = AI65NL_BONUS_HI;
        }
        const int q0 = (code & 0x800u)  ? -a0 : a0;
        const int q1 = (code & 0x1000u) ? -a1 : a1;
        dst_t * out_p = dst + (ig * 16 + r) * K + u * AI65NL_SPAN + h * 64 + 2 * p;
        out_p[0] = cast_from_f32<dst_t>(dr * (float) q0);
        out_p[1] = cast_from_f32<dst_t>(dr * (float) q1);
    }
}

// ---- AI8H rotated-basis CUDA dequantizer ----
template <typename dst_t>
__global__ void k_dequant_ai8h_rot(
    const uint8_t * __restrict__ slice_base,
    dst_t * __restrict__ dst,
    int64_t K,
    int64_t g0,
    int64_t ng) {
    const int64_t nu = K / AI8H_SPAN;
    const int64_t uid = (int64_t) blockIdx.x;
    if (uid >= ng * nu) {
        return;
    }
    const int64_t ig = uid / nu;
    const int64_t u  = uid % nu;
    const int64_t g  = g0 + ig;
    const size_t sb = (size_t) nu * AI8H_UNIT_BYTES;
    const uint8_t * unit = slice_base + (size_t) g * sb + (size_t) u * AI8H_UNIT_BYTES;
    const uint32_t * ds = (const uint32_t *) unit;

    for (int idx = (int) threadIdx.x; idx < 2048; idx += (int) blockDim.x) {
        const int r   = idx >> 7;
        const int col = idx & 127;
        const int k16 = col >> 4;
        const int kin = col & 15;
        const uint32_t dsw = ds[r];
        const float d_top = dev_h2f((uint16_t) (dsw & 0xFFFFu));
        float val = 0.0f;
        if (d_top != 0.0f) {
            const int m = (int) ((dsw >> (16 + 4 * (k16 >> 1))) & 0xFu) + 1;
            const int8_t q = ((const int8_t *) unit)[AI8H_SCALE_BYTES + (k16 * 16 + r) * 16 + kin];
            val = d_top * ((float) m * 0.0625f) * (float) q;
        }
        dst[(ig * 16 + r) * K + u * AI8H_SPAN + col] = cast_from_f32<dst_t>(val);
    }
}

// ---- AIF25_V3 / AIF25_V3_128 rotated-basis CUDA dequantizer ----
__device__ __forceinline__ uint32_t dev_funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
    return sh == 0u ? lo : ((lo >> sh) | (hi << (32u - sh)));
}

template <typename dst_t>
__global__ void k_dequant_aif25_v3_rot(
    const uint8_t * __restrict__ slice_base,
    dst_t * __restrict__ dst,
    int64_t K,
    int64_t g0,
    int64_t ng,
    int span) {
    const int sc_n = span / AIF25_V3_CHUNK_K;
    const size_t blk_b = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    const int64_t sid = (int64_t) blockIdx.x;
    if (sid >= ng * n_span) {
        return;
    }
    const int64_t ig = sid / n_span;
    const int64_t sp = sid % n_span;
    const int64_t g  = g0 + ig;
    const size_t sb = (size_t) n_span * blk_b;
    const uint8_t * blk = slice_base + (size_t) g * sb + (size_t) sp * blk_b;

    // 16 * sc_n * 4 threads (64 or 128 threads): one thread per (row, ch, t)
    const int total_t = 16 * sc_n * 4;
    const int tid = (int) threadIdx.x;
    if (tid >= total_t) {
        return;
    }
    const int t  = tid & 3;
    const int ch = (tid >> 2) % sc_n;
    const int r  = tid >> (2 + (sc_n == 2 ? 1 : 0));

    const float d = dev_h2f(dev_load_u16_unaligned(blk + (size_t) r * 2u));
    dst_t * out_ch = dst + (ig * 16 + r) * K + sp * span + ch * 128;

    const uint8_t * rp_b = blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES + (size_t) r * AIF25_V3_ROW_CHUNK_BYTES;
    const uint32_t sh0 = (t & 1) ? 16u : 0u;
    const int w_base = (t * 5) >> 1;
    const uint32_t wa = dev_load_u32_unaligned(rp_b + 4 * w_base);
    const uint32_t wb = dev_load_u32_unaligned(rp_b + 4 * (w_base + 1));
    const uint32_t wc = dev_load_u32_unaligned(rp_b + 4 * (w_base + 2));
    const uint32_t wd = dev_load_u32_unaligned(rp_b + 4 * ((w_base + 3 == 10) ? 0 : (w_base + 3)));
    const uint32_t u0 = dev_funnel_r(wa, wb, sh0);
    const uint32_t u1 = dev_funnel_r(wb, wc, sh0);
    const uint32_t u2 = dev_funnel_r(wc, wd, sh0);
    uint32_t f[4];
    f[0] = u0;
    f[1] = dev_funnel_r(u0, u1, 20u);
    f[2] = dev_funnel_r(u1, u2,  8u);
    f[3] = dev_funnel_r(u1, u2, 28u);

    for (int kg = 0; kg < 4; ++kg) {
        for (int j = 0; j < 4; ++j) {
            const int p  = t * 16 + kg * 4 + j;
            const int h  = (p >> 1) & 1;
            const int q  = p & 1;
            const int cp = kg * 16 + h * 8 + t * 2 + q;
            float v0 = 0.0f, v1 = 0.0f;
            if (d != 0.0f) {
                const uint32_t s  = (f[kg] >> (5 * j)) & 0xFFFFu;
                const uint32_t pr = s * AIF25_V3_IH3_MUL;
                const uint32_t b3 = (pr >> 24) & 0xFFu;
                const uint32_t b2 = (pr >> 16) & 0xFFu;
                const uint32_t b1 = (pr >>  8) & 0xFFu;
                const uint32_t lv0 = (b3 & 15u) + (b3 >> 4) + (b1 & 15u);
                const uint32_t lv1 = (b2 & 15u) + (b2 >> 4) + (b1 >> 4);
                v0 = d * ((float) lv0 - AIF25_V3_IH3_BIAS);
                v1 = d * ((float) lv1 - AIF25_V3_IH3_BIAS);
            }
            out_ch[2 * cp + 0] = cast_from_f32<dst_t>(v0);
            out_ch[2 * cp + 1] = cast_from_f32<dst_t>(v1);
        }
    }
}

// ---- AIF35_V3 / AIF35_V3_128 rotated-basis CUDA dequantizer ----
template <typename dst_t>
__global__ void k_dequant_aif35_v3_rot(
    const uint8_t * __restrict__ slice_base,
    dst_t * __restrict__ dst,
    int64_t K,
    int64_t g0,
    int64_t ng,
    int span) {
    const int sc_n = span / AIF35_V3_CHUNK_K;
    const size_t blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    const int64_t sid = (int64_t) blockIdx.x;
    if (sid >= ng * n_span) {
        return;
    }
    const int64_t ig = sid / n_span;
    const int64_t sp = sid % n_span;
    const int64_t g  = g0 + ig;
    const size_t sb = (size_t) n_span * blk_b;
    const uint8_t * blk = slice_base + (size_t) g * sb + (size_t) sp * blk_b;

    // 16 * sc_n * 4 threads (64 or 128 threads): one thread per (row, ch, t)
    const int total_t = 16 * sc_n * 4;
    const int tid = (int) threadIdx.x;
    if (tid >= total_t) {
        return;
    }
    const int t  = tid & 3;
    const int ch = (tid >> 2) % sc_n;
    const int r  = tid >> (2 + (sc_n == 2 ? 1 : 0));

    const float d = dev_h2f(dev_load_u16_unaligned(blk + (size_t) r * 2u));
    dst_t * out_ch = dst + (ig * 16 + r) * K + sp * span + ch * 128;
    if (d == 0.0f) {
        for (int kg = 0; kg < 4; ++kg) {
            for (int h = 0; h < 2; ++h) {
                for (int q = 0; q < 2; ++q) {
                    const int c0 = kg * 32 + h * 16 + t * 4 + q * 2;
                    out_ch[c0 + 0] = cast_from_f32<dst_t>(0.0f);
                    out_ch[c0 + 1] = cast_from_f32<dst_t>(0.0f);
                }
            }
        }
        return;
    }

    const uint8_t * rp_b = blk + AIF35_V3_SCALE_BYTES + (size_t) ch * AIF35_V3_CHUNK_BYTES + (size_t) r * AIF35_V3_ROW_CHUNK_BYTES;
    const uint32_t sh0 = (t & 1) ? 16u : 0u;
    const int w_base = (t * 7) >> 1; // 0, 3, 7, 10
    const uint32_t wa = dev_load_u32_unaligned(rp_b + 4 * w_base);
    const uint32_t wb = dev_load_u32_unaligned(rp_b + 4 * (w_base + 1));
    const uint32_t wc = dev_load_u32_unaligned(rp_b + 4 * (w_base + 2));
    const uint32_t wd = dev_load_u32_unaligned(rp_b + 4 * (w_base + 3));
    const uint32_t we = dev_load_u32_unaligned(rp_b + 4 * ((w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4)));
    const uint32_t u0 = dev_funnel_r(wa, wb, sh0);
    const uint32_t u1 = dev_funnel_r(wb, wc, sh0);
    const uint32_t u2 = dev_funnel_r(wc, wd, sh0);
    const uint32_t u3 = dev_funnel_r(wd, we, sh0);
    uint32_t f[8];
    f[0] = u0;
    f[1] = dev_funnel_r(u0, u1, 14u);
    f[2] = dev_funnel_r(u0, u1, 28u);
    f[3] = dev_funnel_r(u1, u2, 10u);
    f[4] = dev_funnel_r(u1, u2, 24u);
    f[5] = dev_funnel_r(u2, u3,  6u);
    f[6] = dev_funnel_r(u2, u3, 20u);
    f[7] = u3 >> 2u;

    for (int kg = 0; kg < 4; ++kg) {
        for (int h = 0; h < 2; ++h) {
            const uint32_t fw = f[2 * kg + h];
            for (int q = 0; q < 2; ++q) {
                const uint32_t s16 = (fw >> (7 * q)) & 0xFFFFu;
                const uint32_t p0  = s16 * AIF35_V3_IH4_MUL_A;
                const uint32_t p1  = s16 * AIF35_V3_IH4_MUL_B;
                const uint32_t u0v = ((p0 >> 28) & 15u) + ((p0 >> 24) & 15u) + ((p0 >> 20) & 15u) + ((p0 >> 16) & 15u);
                const uint32_t u1v = ((p1 >> 28) & 15u) + ((p1 >> 24) & 15u) + ((p1 >> 20) & 15u) + ((p1 >> 16) & 15u);
                const int c0 = kg * 32 + h * 16 + t * 4 + q * 2;
                out_ch[c0 + 0] = cast_from_f32<dst_t>(d * ((float) u0v - AIF35_V3_IH4_BIAS));
                out_ch[c0 + 1] = cast_from_f32<dst_t>(d * ((float) u1v - AIF35_V3_IH4_BIAS));
            }
        }
    }
}

// ---- Standard GGUF non-rotated CUDA dequantizers ----
template <typename dst_t>
__global__ void k_dequant_q8_0(const block_q8_0 * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..31
    const float d = __half2float(src[ib].d);
    dst[ib * 32 + tid] = cast_from_f32<dst_t>(d * (float) src[ib].qs[tid]);
}

template <typename dst_t>
__global__ void k_dequant_q4_0(const block_q4_0 * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..15
    const float d = __half2float(src[ib].d);
    const uint8_t v = src[ib].qs[tid];
    dst[ib * 32 + tid]      = cast_from_f32<dst_t>(((float) (v & 0xF) - 8.0f) * d);
    dst[ib * 32 + tid + 16] = cast_from_f32<dst_t>(((float) (v >>  4) - 8.0f) * d);
}

template <typename dst_t>
__global__ void k_dequant_q4_1(const block_q4_1 * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..15
    const float2 dm = __half22float2(src[ib].dm);
    const uint8_t v = src[ib].qs[tid];
    dst[ib * 32 + tid]      = cast_from_f32<dst_t>((float) (v & 0xF) * dm.x + dm.y);
    dst[ib * 32 + tid + 16] = cast_from_f32<dst_t>((float) (v >>  4) * dm.x + dm.y);
}

template <typename dst_t>
__global__ void k_dequant_q5_0(const block_q5_0 * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..15
    const float d = __half2float(src[ib].d);
    uint32_t qh = 0;
    memcpy(&qh, src[ib].qh, sizeof(qh));
    const int xh0 = ((qh >> (tid +  0)) << 4) & 0x10;
    const int xh1 = ((qh >> (tid + 12))     ) & 0x10;
    const uint8_t v = src[ib].qs[tid];
    dst[ib * 32 + tid]      = cast_from_f32<dst_t>(((float) ((v & 0xF) | xh0) - 16.0f) * d);
    dst[ib * 32 + tid + 16] = cast_from_f32<dst_t>(((float) ((v >>  4) | xh1) - 16.0f) * d);
}

template <typename dst_t>
__global__ void k_dequant_q5_1(const block_q5_1 * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..15
    const float2 dm = __half22float2(src[ib].dm);
    uint32_t qh = 0;
    memcpy(&qh, src[ib].qh, sizeof(qh));
    const int xh0 = ((qh >> (tid +  0)) << 4) & 0x10;
    const int xh1 = ((qh >> (tid + 12))     ) & 0x10;
    const uint8_t v = src[ib].qs[tid];
    dst[ib * 32 + tid]      = cast_from_f32<dst_t>((float) ((v & 0xF) | xh0) * dm.x + dm.y);
    dst[ib * 32 + tid + 16] = cast_from_f32<dst_t>((float) ((v >>  4) | xh1) * dm.x + dm.y);
}

__device__ __forceinline__ void dev_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

template <typename dst_t>
__global__ void k_dequant_q2_K(const block_q2_K * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..63
    const int n = tid >> 5;
    const int l = tid & 31;
    const int is = 8 * n + (l >> 4);
    const uint8_t q = src[ib].qs[32 * n + l];
    const float2 dm = __half22float2(src[ib].dm);
    dst_t * y = dst + ib * QK_K + 128 * n;
    y[l +  0] = cast_from_f32<dst_t>(dm.x * (src[ib].scales[is + 0] & 0xF) * ((q >> 0) & 3) - dm.y * (src[ib].scales[is + 0] >> 4));
    y[l + 32] = cast_from_f32<dst_t>(dm.x * (src[ib].scales[is + 2] & 0xF) * ((q >> 2) & 3) - dm.y * (src[ib].scales[is + 2] >> 4));
    y[l + 64] = cast_from_f32<dst_t>(dm.x * (src[ib].scales[is + 4] & 0xF) * ((q >> 4) & 3) - dm.y * (src[ib].scales[is + 4] >> 4));
    y[l + 96] = cast_from_f32<dst_t>(dm.x * (src[ib].scales[is + 6] & 0xF) * ((q >> 6) & 3) - dm.y * (src[ib].scales[is + 6] >> 4));
}

template <typename dst_t>
__global__ void k_dequant_q3_K(const block_q3_K * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..63
    const int r = tid >> 2;
    const int t = r >> 1;
    const int is0 = r & 1;
    const int l0 = 16 * is0 + 4 * (tid & 3);
    const int n = t >> 2;
    const int j = t & 3;
    const uint8_t m = (uint8_t) (1u << (4 * n + j));
    const int is = 8 * n + 2 * j + is0;
    const int shift = 2 * j;
    const int8_t us = (int8_t) (
        is <  4 ? ((src[ib].scales[is]     & 0xF) | (((src[ib].scales[is + 8] >> 0) & 3) << 4)) :
        is <  8 ? ((src[ib].scales[is]     & 0xF) | (((src[ib].scales[is + 4] >> 2) & 3) << 4)) :
        is < 12 ? ((src[ib].scales[is - 8] >>  4) | (((src[ib].scales[is]     >> 4) & 3) << 4)) :
                  ((src[ib].scales[is - 8] >>  4) | (((src[ib].scales[is - 4] >> 6) & 3) << 4)));
    const float dl = __half2float(src[ib].d) * (float) (us - 32);
    dst_t * y = dst + ib * QK_K + 128 * n + 32 * j;
    const uint8_t * q = src[ib].qs + 32 * n;
    const uint8_t * hm = src[ib].hmask;
    for (int l = l0; l < l0 + 4; ++l) {
        y[l] = cast_from_f32<dst_t>(dl * (float) ((int8_t) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
    }
}

template <typename dst_t>
__global__ void k_dequant_q4_K(const block_q4_K * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..31
    const int il = tid >> 3;
    const int ir = tid & 7;
    const int is = 2 * il;
    const float2 dm = __half22float2(src[ib].dm);
    const uint8_t * q = src[ib].qs + 32 * il + 4 * ir;
    uint8_t sc = 0, m = 0;
    dev_get_scale_min_k4(is + 0, src[ib].scales, sc, m);
    const float d1 = dm.x * sc, m1 = dm.y * m;
    dev_get_scale_min_k4(is + 1, src[ib].scales, sc, m);
    const float d2 = dm.x * sc, m2 = dm.y * m;
    dst_t * y = dst + ib * QK_K + 64 * il + 4 * ir;
    for (int l = 0; l < 4; ++l) {
        y[l +  0] = cast_from_f32<dst_t>(d1 * (float) (q[l] & 0xF) - m1);
        y[l + 32] = cast_from_f32<dst_t>(d2 * (float) (q[l] >>  4) - m2);
    }
}

template <typename dst_t>
__global__ void k_dequant_q5_K(const block_q5_K * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..63
    const int il = tid >> 4;
    const int ir = tid & 15;
    const int is = 2 * il;
    const float2 dm = __half22float2(src[ib].dm);
    const uint8_t * ql = src[ib].qs + 32 * il + 2 * ir;
    const uint8_t * qh = src[ib].qh + 2 * ir;
    uint8_t sc = 0, m = 0;
    dev_get_scale_min_k4(is + 0, src[ib].scales, sc, m);
    const float d1 = dm.x * sc, m1 = dm.y * m;
    dev_get_scale_min_k4(is + 1, src[ib].scales, sc, m);
    const float d2 = dm.x * sc, m2 = dm.y * m;
    dst_t * y = dst + ib * QK_K + 64 * il + 2 * ir;
    uint8_t hm = (uint8_t) (1u << (2 * il));
    y[ 0] = cast_from_f32<dst_t>(d1 * (float) ((ql[0] & 0xF) + ((qh[0] & hm) ? 16 : 0)) - m1);
    y[ 1] = cast_from_f32<dst_t>(d1 * (float) ((ql[1] & 0xF) + ((qh[1] & hm) ? 16 : 0)) - m1);
    hm <<= 1;
    y[32] = cast_from_f32<dst_t>(d2 * (float) ((ql[0] >>  4) + ((qh[0] & hm) ? 16 : 0)) - m2);
    y[33] = cast_from_f32<dst_t>(d2 * (float) ((ql[1] >>  4) + ((qh[1] & hm) ? 16 : 0)) - m2);
}

template <typename dst_t>
__global__ void k_dequant_q6_K(const block_q6_K * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..63
    const int ip = tid >> 5;
    const int il = tid & 31;
    const int is = 8 * ip + (il >> 4);
    const float d = __half2float(src[ib].d);
    const uint8_t * ql = src[ib].ql + 64 * ip + il;
    const uint8_t   qh = src[ib].qh[32 * ip + il];
    const int8_t  * sc = src[ib].scales + is;
    dst_t * y = dst + ib * QK_K + 128 * ip + il;
    y[ 0] = cast_from_f32<dst_t>(d * (float) sc[0] * (float) ((int8_t) ((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
    y[32] = cast_from_f32<dst_t>(d * (float) sc[2] * (float) ((int8_t) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
    y[64] = cast_from_f32<dst_t>(d * (float) sc[4] * (float) ((int8_t) ((ql[ 0] >>  4) | (((qh >> 4) & 3) << 4)) - 32));
    y[96] = cast_from_f32<dst_t>(d * (float) sc[6] * (float) ((int8_t) ((ql[32] >>  4) | (((qh >> 6) & 3) << 4)) - 32));
}

template <typename dst_t>
__global__ void k_dequant_mxfp4(const block_mxfp4 * __restrict__ src, dst_t * __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = (int64_t) blockIdx.x;
    if (ib >= n_blocks) return;
    const int tid = (int) threadIdx.x; // 0..15
    const float d = dev_e8m0_to_fp32_half(src[ib].e);
    const uint8_t v = src[ib].qs[tid];
    dst[ib * QK_MXFP4 + tid]      = cast_from_f32<dst_t>(d * (float) d_kvalues_mxfp4[v & 0x0Fu]);
    dst[ib * QK_MXFP4 + tid + 16] = cast_from_f32<dst_t>(d * (float) d_kvalues_mxfp4[v >> 4]);
}

template <typename dst_t>
amp_status_t launch_dequant_rows_typed(
    ggml_type       t,
    const uint8_t * slice_base,
    int64_t         K,
    int64_t         row_start,
    int64_t         row_count,
    int32_t         unrotate,
    dst_t *         dev_out,
    cudaStream_t    stream) {
    if (amp_train::is_ai_plus_type(t)) {
        const int64_t g0 = row_start / 16;
        const int64_t ng = row_count / 16;
        if (t == GGML_TYPE_AI65NL) {
            const int64_t nblk = ng * (K / AI65NL_SPAN);
            k_dequant_ai65nl_rot<dst_t><<<(unsigned) nblk, 256, 0, stream>>>(slice_base, dev_out, K, g0, ng);
        } else if (t == GGML_TYPE_AI8H) {
            const int64_t nblk = ng * (K / AI8H_SPAN);
            k_dequant_ai8h_rot<dst_t><<<(unsigned) nblk, 256, 0, stream>>>(slice_base, dev_out, K, g0, ng);
        } else if (t == GGML_TYPE_AIF25_V3 || t == GGML_TYPE_AIF25_V3_128) {
            const int span = (t == GGML_TYPE_AIF25_V3) ? 256 : 128;
            const int64_t nblk = ng * (K / span);
            k_dequant_aif25_v3_rot<dst_t><<<(unsigned) nblk, (span == 256) ? 128 : 64, 0, stream>>>(slice_base, dev_out, K, g0, ng, span);
        } else if (t == GGML_TYPE_AIF35_V3 || t == GGML_TYPE_AIF35_V3_128) {
            const int span = (t == GGML_TYPE_AIF35_V3) ? 256 : 128;
            const int64_t nblk = ng * (K / span);
            k_dequant_aif35_v3_rot<dst_t><<<(unsigned) nblk, (span == 256) ? 128 : 64, 0, stream>>>(slice_base, dev_out, K, g0, ng, span);
        } else if (t == GGML_TYPE_AIF25_U || t == GGML_TYPE_AIF25_U2 || t == GGML_TYPE_AIF25_U2_512) {
            const int cps = (t == GGML_TYPE_AIF25_U) ? 1 : (t == GGML_TYPE_AIF25_U2_512) ? 4 : 5;
            const int64_t nblk = ng * (K / 128);
            k_dequant_aif25_rot<dst_t><<<(unsigned) nblk, 256, 0, stream>>>(slice_base, dev_out, K, g0, ng, cps);
        } else if (t == GGML_TYPE_AIF175_U2) {
            const int64_t nblk = ng * (K / 512);
            k_dequant_aif175_rot<dst_t><<<(unsigned) nblk, 256, 0, stream>>>(slice_base, dev_out, K, g0, ng);
        } else if (ggml_ait_rate(t) != 0) {
            const int64_t total = row_count * K;
            const int64_t grid = (total + 255) / 256;
            k_dequant_ait_rot<dst_t><<<(unsigned) grid, 256, 0, stream>>>(
                slice_base, dev_out, K, row_start, row_count, ggml_ait_rate(t), ggml_ait_code(t));
        } else if (ggml_ai4v2_rate(t) != 0) {
            const int units = ggml_ai4v2_chunks(t);
            const int64_t nblk = ng * (K / ((int64_t) units * AI4U_UK)) * units;
            k_dequant_ai4_v2_rot<dst_t><<<(unsigned) nblk, 256, 0, stream>>>(
                slice_base, dev_out, K, g0, ng, ggml_ai4_rate(t), ggml_ai4_trellis_mul(t), units);
        } else if (ggml_ai4_rate(t) != 0) {
            const int64_t nblk = ng * (K / AI4U_UK);
            k_dequant_ai4_unit_rot<dst_t><<<(unsigned) nblk, 256, 0, stream>>>(
                slice_base, dev_out, K, g0, ng, ggml_ai4_rate(t), ggml_ai4_trellis_mul(t));
        } else {
            return amp_train::set_err(AMP_ERR_UNSUPPORTED_TYPE, "CUDA AI+ dequant missing for %s", ggml_type_name(t));
        }
        if (unrotate) {
            const int32_t rb = amp_type_rot_block((int32_t) t, K);
            const int64_t grid = row_count * (K / rb);
            k_amp_fwht_rows<dst_t, dst_t><<<(unsigned) grid, (unsigned) rb, 0, stream>>>(
                dev_out, dev_out, row_count, K, rb, 1);
        }
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return amp_train::set_err(AMP_ERR_CUDA, "CUDA AI+ dequant launch failed: %s", cudaGetErrorString(err));
        }
        return AMP_OK;
    }

    // Standard non-rotated allowlisted types.
    const size_t row_b = ggml_row_size(t, K);
    const uint8_t * src_rows = slice_base + (size_t) row_start * row_b;
    const int64_t total = row_count * K;
    if (t == GGML_TYPE_F32) {
        k_amp_cast_2d<float, dst_t><<<(unsigned) ((total + 255) / 256), 256, 0, stream>>>(
            (const float *) src_rows, K, dev_out, K, row_count, K);
    } else if (t == GGML_TYPE_F16) {
        k_amp_cast_2d<half, dst_t><<<(unsigned) ((total + 255) / 256), 256, 0, stream>>>(
            (const half *) src_rows, K, dev_out, K, row_count, K);
    } else if (t == GGML_TYPE_BF16) {
        k_amp_cast_2d<__nv_bfloat16, dst_t><<<(unsigned) ((total + 255) / 256), 256, 0, stream>>>(
            (const __nv_bfloat16 *) src_rows, K, dev_out, K, row_count, K);
    } else if (t == GGML_TYPE_Q8_0) {
        k_dequant_q8_0<dst_t><<<(unsigned) (total / 32), 32, 0, stream>>>((const block_q8_0 *) src_rows, dev_out, total / 32);
    } else if (t == GGML_TYPE_Q4_0) {
        k_dequant_q4_0<dst_t><<<(unsigned) (total / 32), 16, 0, stream>>>((const block_q4_0 *) src_rows, dev_out, total / 32);
    } else if (t == GGML_TYPE_Q4_1) {
        k_dequant_q4_1<dst_t><<<(unsigned) (total / 32), 16, 0, stream>>>((const block_q4_1 *) src_rows, dev_out, total / 32);
    } else if (t == GGML_TYPE_Q5_0) {
        k_dequant_q5_0<dst_t><<<(unsigned) (total / 32), 16, 0, stream>>>((const block_q5_0 *) src_rows, dev_out, total / 32);
    } else if (t == GGML_TYPE_Q5_1) {
        k_dequant_q5_1<dst_t><<<(unsigned) (total / 32), 16, 0, stream>>>((const block_q5_1 *) src_rows, dev_out, total / 32);
    } else if (t == GGML_TYPE_Q2_K) {
        k_dequant_q2_K<dst_t><<<(unsigned) (total / QK_K), 64, 0, stream>>>((const block_q2_K *) src_rows, dev_out, total / QK_K);
    } else if (t == GGML_TYPE_Q3_K) {
        k_dequant_q3_K<dst_t><<<(unsigned) (total / QK_K), 64, 0, stream>>>((const block_q3_K *) src_rows, dev_out, total / QK_K);
    } else if (t == GGML_TYPE_Q4_K) {
        k_dequant_q4_K<dst_t><<<(unsigned) (total / QK_K), 32, 0, stream>>>((const block_q4_K *) src_rows, dev_out, total / QK_K);
    } else if (t == GGML_TYPE_Q5_K) {
        k_dequant_q5_K<dst_t><<<(unsigned) (total / QK_K), 64, 0, stream>>>((const block_q5_K *) src_rows, dev_out, total / QK_K);
    } else if (t == GGML_TYPE_Q6_K) {
        k_dequant_q6_K<dst_t><<<(unsigned) (total / QK_K), 64, 0, stream>>>((const block_q6_K *) src_rows, dev_out, total / QK_K);
    } else if (t == GGML_TYPE_MXFP4) {
        k_dequant_mxfp4<dst_t><<<(unsigned) (total / QK_MXFP4), 16, 0, stream>>>((const block_mxfp4 *) src_rows, dev_out, total / QK_MXFP4);
    } else {
        return amp_train::set_err(AMP_ERR_UNSUPPORTED_TYPE, "CUDA standard dequant unsupported for %s", ggml_type_name(t));
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return amp_train::set_err(AMP_ERR_CUDA, "CUDA standard dequant launch failed: %s", cudaGetErrorString(err));
    }
    return AMP_OK;
}

cudaDataType_t to_cuda_dtype(amp_dtype_t dt) {
    switch (dt) {
        case AMP_DTYPE_F32:  return CUDA_R_32F;
        case AMP_DTYPE_F16:  return CUDA_R_16F;
        case AMP_DTYPE_BF16: return CUDA_R_16BF;
        default:             return CUDA_R_32F;
    }
}

amp_status_t launch_cast_2d(
    const void * src, amp_dtype_t src_dt, int64_t src_ld,
    void * dst, amp_dtype_t dst_dt, int64_t dst_ld,
    int64_t rows, int64_t cols, cudaStream_t stream) {
    const int64_t total = rows * cols;
    const unsigned grid = (unsigned) ((total + 255) / 256);
    if (src_dt == AMP_DTYPE_F32 && dst_dt == AMP_DTYPE_F32) {
        k_amp_cast_2d<float, float><<<grid, 256, 0, stream>>>((const float *) src, src_ld, (float *) dst, dst_ld, rows, cols);
    } else if (src_dt == AMP_DTYPE_F32 && dst_dt == AMP_DTYPE_F16) {
        k_amp_cast_2d<float, half><<<grid, 256, 0, stream>>>((const float *) src, src_ld, (half *) dst, dst_ld, rows, cols);
    } else if (src_dt == AMP_DTYPE_F32 && dst_dt == AMP_DTYPE_BF16) {
        k_amp_cast_2d<float, __nv_bfloat16><<<grid, 256, 0, stream>>>((const float *) src, src_ld, (__nv_bfloat16 *) dst, dst_ld, rows, cols);
    } else if (src_dt == AMP_DTYPE_F16 && dst_dt == AMP_DTYPE_F32) {
        k_amp_cast_2d<half, float><<<grid, 256, 0, stream>>>((const half *) src, src_ld, (float *) dst, dst_ld, rows, cols);
    } else if (src_dt == AMP_DTYPE_F16 && dst_dt == AMP_DTYPE_F16) {
        k_amp_cast_2d<half, half><<<grid, 256, 0, stream>>>((const half *) src, src_ld, (half *) dst, dst_ld, rows, cols);
    } else if (src_dt == AMP_DTYPE_F16 && dst_dt == AMP_DTYPE_BF16) {
        k_amp_cast_2d<half, __nv_bfloat16><<<grid, 256, 0, stream>>>((const half *) src, src_ld, (__nv_bfloat16 *) dst, dst_ld, rows, cols);
    } else if (src_dt == AMP_DTYPE_BF16 && dst_dt == AMP_DTYPE_F32) {
        k_amp_cast_2d<__nv_bfloat16, float><<<grid, 256, 0, stream>>>((const __nv_bfloat16 *) src, src_ld, (float *) dst, dst_ld, rows, cols);
    } else if (src_dt == AMP_DTYPE_BF16 && dst_dt == AMP_DTYPE_F16) {
        k_amp_cast_2d<__nv_bfloat16, half><<<grid, 256, 0, stream>>>((const __nv_bfloat16 *) src, src_ld, (half *) dst, dst_ld, rows, cols);
    } else if (src_dt == AMP_DTYPE_BF16 && dst_dt == AMP_DTYPE_BF16) {
        k_amp_cast_2d<__nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, stream>>>((const __nv_bfloat16 *) src, src_ld, (__nv_bfloat16 *) dst, dst_ld, rows, cols);
    } else {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "unsupported CUDA cast %d -> %d", (int) src_dt, (int) dst_dt);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return amp_train::set_err(AMP_ERR_CUDA, "k_amp_cast_2d launch failed: %s", cudaGetErrorString(err));
    }
    return AMP_OK;
}

amp_status_t launch_fwht_typed(
    const void * src, amp_dtype_t src_dt,
    void * dst, amp_dtype_t dst_dt,
    int64_t N, int64_t K, int32_t rb, int32_t inverse, cudaStream_t stream) {
    const unsigned grid = (unsigned) (N * (K / rb));
    if (src_dt == AMP_DTYPE_F32 && dst_dt == AMP_DTYPE_F32) {
        k_amp_fwht_rows<float, float><<<grid, (unsigned) rb, 0, stream>>>((const float *) src, (float *) dst, N, K, rb, inverse);
    } else if (src_dt == AMP_DTYPE_F32 && dst_dt == AMP_DTYPE_F16) {
        k_amp_fwht_rows<float, half><<<grid, (unsigned) rb, 0, stream>>>((const float *) src, (half *) dst, N, K, rb, inverse);
    } else if (src_dt == AMP_DTYPE_F32 && dst_dt == AMP_DTYPE_BF16) {
        k_amp_fwht_rows<float, __nv_bfloat16><<<grid, (unsigned) rb, 0, stream>>>((const float *) src, (__nv_bfloat16 *) dst, N, K, rb, inverse);
    } else if (src_dt == AMP_DTYPE_F16 && dst_dt == AMP_DTYPE_F16) {
        k_amp_fwht_rows<half, half><<<grid, (unsigned) rb, 0, stream>>>((const half *) src, (half *) dst, N, K, rb, inverse);
    } else if (src_dt == AMP_DTYPE_F16 && dst_dt == AMP_DTYPE_F32) {
        k_amp_fwht_rows<half, float><<<grid, (unsigned) rb, 0, stream>>>((const half *) src, (float *) dst, N, K, rb, inverse);
    } else if (src_dt == AMP_DTYPE_F16 && dst_dt == AMP_DTYPE_BF16) {
        k_amp_fwht_rows<half, __nv_bfloat16><<<grid, (unsigned) rb, 0, stream>>>((const half *) src, (__nv_bfloat16 *) dst, N, K, rb, inverse);
    } else if (src_dt == AMP_DTYPE_BF16 && dst_dt == AMP_DTYPE_BF16) {
        k_amp_fwht_rows<__nv_bfloat16, __nv_bfloat16><<<grid, (unsigned) rb, 0, stream>>>((const __nv_bfloat16 *) src, (__nv_bfloat16 *) dst, N, K, rb, inverse);
    } else if (src_dt == AMP_DTYPE_BF16 && dst_dt == AMP_DTYPE_F32) {
        k_amp_fwht_rows<__nv_bfloat16, float><<<grid, (unsigned) rb, 0, stream>>>((const __nv_bfloat16 *) src, (float *) dst, N, K, rb, inverse);
    } else if (src_dt == AMP_DTYPE_BF16 && dst_dt == AMP_DTYPE_F16) {
        k_amp_fwht_rows<__nv_bfloat16, half><<<grid, (unsigned) rb, 0, stream>>>((const __nv_bfloat16 *) src, (half *) dst, N, K, rb, inverse);
    } else {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "unsupported CUDA FWHT dtype %d -> %d", (int) src_dt, (int) dst_dt);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return amp_train::set_err(AMP_ERR_CUDA, "k_amp_fwht_rows launch failed: %s", cudaGetErrorString(err));
    }
    return AMP_OK;
}

bool valid_cuda_dtype(amp_dtype_t dt) {
    return dt == AMP_DTYPE_F32 || dt == AMP_DTYPE_F16 || dt == AMP_DTYPE_BF16;
}

int get_ptr_device(const void * ptr) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess && attr.device >= 0) {
        return attr.device;
    }
    int cur = 0;
    (void) cudaGetDevice(&cur);
    return cur;
}

} // namespace

extern "C" {

int32_t amp_has_cuda(void) {
    return 1;
}

int32_t amp_cuda_runtime_version(void) {
    int v = 0;
    if (cudaRuntimeGetVersion(&v) != cudaSuccess) {
        return CUDART_VERSION;
    }
    return (int32_t) v;
}

amp_status_t amp_dequant_rows_cuda(
    int32_t      ggml_type_i,
    const void * dev_base,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    int64_t      row_start,
    int64_t      row_count,
    int32_t      unrotate,
    amp_dtype_t  out_dtype,
    void *       dev_out,
    void *       cuda_stream) {
    try {
        amp_train::clear_err();
        if (!dev_base || (!dev_out && row_count > 0) || !valid_cuda_dtype(out_dtype)) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_dequant_rows_cuda: invalid args");
        }
        size_t slice_bytes = 0;
        const amp_status_t vst = amp_train::validate_slice_and_rows(
            ggml_type_i, base_nbytes, K, M, slice_idx, row_start, row_count, &slice_bytes);
        if (vst != AMP_OK) {
            return vst;
        }
        if (row_count == 0) {
            return AMP_OK;
        }
        const int dev = get_ptr_device(dev_out);
        CudaDeviceGuard guard(dev);
        if (!guard.active) {
            return amp_train::set_err(AMP_ERR_CUDA, "amp_dequant_rows_cuda: failed to select device %d", dev);
        }
        const ggml_type t = (ggml_type) ggml_type_i;
        const uint8_t * slice_base = (const uint8_t *) dev_base + (size_t) slice_idx * slice_bytes;
        const cudaStream_t stream = (cudaStream_t) cuda_stream;

        if (out_dtype == AMP_DTYPE_F32) {
            return launch_dequant_rows_typed<float>(t, slice_base, K, row_start, row_count, unrotate, (float *) dev_out, stream);
        }
        if (out_dtype == AMP_DTYPE_F16) {
            return launch_dequant_rows_typed<half>(t, slice_base, K, row_start, row_count, unrotate, (half *) dev_out, stream);
        }
        return launch_dequant_rows_typed<__nv_bfloat16>(t, slice_base, K, row_start, row_count, unrotate, (__nv_bfloat16 *) dev_out, stream);
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_dequant_rows_cuda exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_dequant_rows_cuda unknown exception");
    }
}

amp_status_t amp_fwht_rows_cuda(
    const float * dev_src,
    float *       dev_dst,
    int64_t       N,
    int64_t       K,
    int32_t       rb,
    int32_t       inverse,
    void *        cuda_stream) {
    try {
        amp_train::clear_err();
        if (!dev_src || !dev_dst || N < 0 || K <= 0 || (rb != 128 && rb != 256) || (K % rb) != 0) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_fwht_rows_cuda: invalid args");
        }
        if (N == 0) {
            return AMP_OK;
        }
        const int dev = get_ptr_device(dev_dst);
        CudaDeviceGuard guard(dev);
        if (!guard.active) {
            return amp_train::set_err(AMP_ERR_CUDA, "amp_fwht_rows_cuda: cudaSetDevice failed");
        }
        return launch_fwht_typed(dev_src, AMP_DTYPE_F32, dev_dst, AMP_DTYPE_F32, N, K, rb, inverse, (cudaStream_t) cuda_stream);
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_fwht_rows_cuda exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_fwht_rows_cuda unknown exception");
    }
}

// Forward: Y[N, M] = X[N, K] @ W[M, K]^T
// Chunks over both N (N_chunk) and M (M_tile) strictly inside caller-owned dev_workspace.
amp_status_t amp_linear_forward_cuda(
    int32_t      ggml_type_i,
    const void * dev_base,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    const void * dev_x,
    amp_dtype_t  x_dtype,
    int64_t      N,
    void *       dev_y,
    amp_dtype_t  y_dtype,
    amp_dtype_t  tile_dtype,
    void *       dev_workspace,
    size_t       workspace_bytes,
    void *       cuda_stream) {
    try {
        amp_train::clear_err();
        if (!dev_base || (!dev_x && N > 0) || (!dev_y && N > 0) || !dev_workspace ||
            !valid_cuda_dtype(x_dtype) || !valid_cuda_dtype(y_dtype) || !valid_cuda_dtype(tile_dtype) || N < 0) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_linear_forward_cuda: invalid args");
        }
        size_t slice_bytes = 0;
        const amp_status_t vst = amp_train::validate_slice_and_rows(
            ggml_type_i, base_nbytes, K, M, slice_idx, 0, M, &slice_bytes);
        if (vst != AMP_OK) {
            return vst;
        }
        if (N == 0) {
            return AMP_OK;
        }

        const int dev = get_ptr_device(dev_y);
        CudaDeviceGuard guard(dev);
        if (!guard.active) {
            return amp_train::set_err(AMP_ERR_CUDA, "amp_linear_forward_cuda: cudaSetDevice failed");
        }
        cublasHandle_t handle = get_thread_cublas_handle(dev);
        if (!handle) {
            return amp_train::set_err(AMP_ERR_CUDA, "amp_linear_forward_cuda: cublasCreate failed");
        }
        const cudaStream_t stream = (cudaStream_t) cuda_stream;
        if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
            return amp_train::set_err(AMP_ERR_CUDA, "amp_linear_forward_cuda: cublasSetStream failed");
        }

        const ggml_type t = (ggml_type) ggml_type_i;
        const int32_t rb = amp_type_rot_block(ggml_type_i, K);
        const bool use_rot = (rb > 0 && M >= N);
        const bool need_x_buf = use_rot || (x_dtype != tile_dtype);
        const bool need_y_tmp = (y_dtype != tile_dtype && y_dtype != AMP_DTYPE_F32);
        const bool need_w_f32_unrot = (rb > 0 && !use_rot && tile_dtype != AMP_DTYPE_F32);

        const size_t tile_eb = amp_train::dtype_nbytes(tile_dtype);
        const size_t x_eb    = amp_train::dtype_nbytes(x_dtype);
        const size_t y_eb    = amp_train::dtype_nbytes(y_dtype);
        const int64_t align_m = (ggml_ait_rate(t) != 0) ? 32 : (amp_train::is_ai_plus_type(t) ? 16 : 1);

        // Partition dev_workspace cleanly across (X'_chunk, W_tile, optional Y_tmp_f32) with 256-byte alignment.
        // Shrink n_chunk until at least align_m weight rows fit (prevents spurious OOM on small workspaces).
        int64_t n_chunk = std::min<int64_t>(N, 512);
        size_t x_buf_bytes = 0;
        int64_t m_tile = 0;
        for (;;) {
            x_buf_bytes = need_x_buf ? amp_train::align_up_256((size_t) n_chunk * (size_t) K * tile_eb) : 0u;
            const size_t rem_bytes = (workspace_bytes > x_buf_bytes + 1024u) ? (workspace_bytes - x_buf_bytes - 768u) : 0u;
            const size_t bytes_per_row_w = (size_t) K * (need_w_f32_unrot ? (4u + tile_eb) : tile_eb)
                                         + (need_y_tmp ? (size_t) n_chunk * 4u : 0u);
            m_tile = (bytes_per_row_w > 0) ? (int64_t) (rem_bytes / bytes_per_row_w) : 0;
            m_tile = (m_tile / align_m) * align_m;
            if ((m_tile >= align_m && (!need_x_buf || x_buf_bytes * 2u <= workspace_bytes)) || n_chunk <= 1) {
                break;
            }
            n_chunk = std::max<int64_t>(1, n_chunk / 2);
        }
        m_tile = std::min<int64_t>(m_tile, M);
        if (m_tile < align_m) {
            return amp_train::set_err(AMP_ERR_OOM,
                "amp_linear_forward_cuda: workspace %zu B too small for K=%lld align_m=%lld",
                workspace_bytes, (long long) K, (long long) align_m);
        }

        uint8_t * ws = (uint8_t *) dev_workspace;
        void * x_work = ws;
        ws += x_buf_bytes;
        const size_t w_f32_bytes = need_w_f32_unrot ? amp_train::align_up_256((size_t) m_tile * (size_t) K * 4u) : 0u;
        float * w_f32_scratch = need_w_f32_unrot ? (float *) ws : nullptr;
        ws += w_f32_bytes;
        const size_t w_buf_bytes = amp_train::align_up_256((size_t) m_tile * (size_t) K * tile_eb);
        void * w_work = ws;
        ws += w_buf_bytes;
        void * y_tmp_f32 = need_y_tmp ? (void *) ws : nullptr;

        const uint8_t * slice_base = (const uint8_t *) dev_base + (size_t) slice_idx * slice_bytes;
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        const cudaDataType_t c_ab = to_cuda_dtype(tile_dtype);
        const cudaDataType_t c_out = need_y_tmp ? CUDA_R_32F : to_cuda_dtype(y_dtype);

        for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
            const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
            const uint8_t * x_src = (const uint8_t *) dev_x + (size_t) n0 * (size_t) K * x_eb;
            const void * x_eff = x_src;
            if (use_rot) {
                // Rotate X in FP32 inside shared memory and cast straight to tile_dtype.
                const amp_status_t fst = launch_fwht_typed(x_src, x_dtype, x_work, tile_dtype, nc, K, rb, 0, stream);
                if (fst != AMP_OK) return fst;
                x_eff = x_work;
            } else if (x_dtype != tile_dtype) {
                const amp_status_t cst = launch_cast_2d(x_src, x_dtype, K, x_work, tile_dtype, K, nc, K, stream);
                if (cst != AMP_OK) return cst;
                x_eff = x_work;
            }

            for (int64_t r0 = 0; r0 < M; r0 += m_tile) {
                const int64_t mt = std::min<int64_t>(m_tile, M - r0);
                // Dequantize W_tile (without unrotate when use_rot, else unrotate in FP32 -> w_work out-of-place).
                if (need_w_f32_unrot) {
                    const amp_status_t dst = launch_dequant_rows_typed<float>(t, slice_base, K, r0, mt, 0, w_f32_scratch, stream);
                    if (dst != AMP_OK) return dst;
                    const amp_status_t fst = launch_fwht_typed(w_f32_scratch, AMP_DTYPE_F32, w_work, tile_dtype, mt, K, rb, 1, stream);
                    if (fst != AMP_OK) return fst;
                } else if (tile_dtype == AMP_DTYPE_F32) {
                    const amp_status_t dst = launch_dequant_rows_typed<float>(t, slice_base, K, r0, mt, use_rot ? 0 : 1, (float *) w_work, stream);
                    if (dst != AMP_OK) return dst;
                } else if (tile_dtype == AMP_DTYPE_F16) {
                    const amp_status_t dst = launch_dequant_rows_typed<half>(t, slice_base, K, r0, mt, use_rot ? 0 : 1, (half *) w_work, stream);
                    if (dst != AMP_OK) return dst;
                } else {
                    const amp_status_t dst = launch_dequant_rows_typed<__nv_bfloat16>(t, slice_base, K, r0, mt, use_rot ? 0 : 1, (__nv_bfloat16 *) w_work, stream);
                    if (dst != AMP_OK) return dst;
                }

                // Column-major cuBLAS forward layout:
                // C[Mt, Nc] = A^T @ B where A = W'_tile (lda=K), B = X'_chunk (ldb=K), C = Y+r0 (ldc=M)
                void * c_ptr = need_y_tmp
                    ? y_tmp_f32
                    : (void *) ((uint8_t *) dev_y + ((size_t) n0 * (size_t) M + (size_t) r0) * y_eb);
                const int ldc = need_y_tmp ? (int) mt : (int) M;

                const cublasStatus_t cb = cublasGemmEx(
                    handle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    (int) mt, (int) nc, (int) K,
                    &alpha,
                    w_work, c_ab, (int) K,
                    x_eff,  c_ab, (int) K,
                    &beta,
                    c_ptr,  c_out, ldc,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (cb != CUBLAS_STATUS_SUCCESS) {
                    return amp_train::set_err(AMP_ERR_CUDA, "amp_linear_forward_cuda: cublasGemmEx failed (%d)", (int) cb);
                }

                if (need_y_tmp) {
                    uint8_t * y_dst = (uint8_t *) dev_y + ((size_t) n0 * (size_t) M + (size_t) r0) * y_eb;
                    const amp_status_t cst = launch_cast_2d(y_tmp_f32, AMP_DTYPE_F32, mt, y_dst, y_dtype, M, nc, mt, stream);
                    if (cst != AMP_OK) return cst;
                }
            }
        }
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_linear_forward_cuda exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_linear_forward_cuda unknown exception");
    }
}

// Backward: dX[N, K] = dY[N, M] @ W[M, K]
// Accumulates dX'_chunk in FP32 across M_tiles, then applies one inverse FWHT Q^T -> dx_dtype.
amp_status_t amp_linear_backward_dx_cuda(
    int32_t      ggml_type_i,
    const void * dev_base,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    const void * dev_dy,
    amp_dtype_t  dy_dtype,
    int64_t      N,
    void *       dev_dx,
    amp_dtype_t  dx_dtype,
    amp_dtype_t  tile_dtype,
    void *       dev_workspace,
    size_t       workspace_bytes,
    void *       cuda_stream) {
    try {
        amp_train::clear_err();
        if (!dev_base || (!dev_dy && N > 0) || (!dev_dx && N > 0) || !dev_workspace ||
            !valid_cuda_dtype(dy_dtype) || !valid_cuda_dtype(dx_dtype) || !valid_cuda_dtype(tile_dtype) || N < 0) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_linear_backward_dx_cuda: invalid args");
        }
        size_t slice_bytes = 0;
        const amp_status_t vst = amp_train::validate_slice_and_rows(
            ggml_type_i, base_nbytes, K, M, slice_idx, 0, M, &slice_bytes);
        if (vst != AMP_OK) {
            return vst;
        }
        if (N == 0) {
            return AMP_OK;
        }

        const int dev = get_ptr_device(dev_dx);
        CudaDeviceGuard guard(dev);
        if (!guard.active) {
            return amp_train::set_err(AMP_ERR_CUDA, "amp_linear_backward_dx_cuda: cudaSetDevice failed");
        }
        cublasHandle_t handle = get_thread_cublas_handle(dev);
        if (!handle) {
            return amp_train::set_err(AMP_ERR_CUDA, "amp_linear_backward_dx_cuda: cublasCreate failed");
        }
        const cudaStream_t stream = (cudaStream_t) cuda_stream;
        if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
            return amp_train::set_err(AMP_ERR_CUDA, "amp_linear_backward_dx_cuda: cublasSetStream failed");
        }

        // Prevent silent FP16 gradient underflow: when incoming dY is FP32 or BF16 (wide exponent range),
        // promote FP16 tile backward compute to FP32 so small unscaled gradients (< 6.1e-5) never vanish.
        const amp_dtype_t eff_tile_dtype =
            (tile_dtype == AMP_DTYPE_F16 && dy_dtype != AMP_DTYPE_F16) ? AMP_DTYPE_F32 : tile_dtype;

        const ggml_type t = (ggml_type) ggml_type_i;
        const int32_t rb = amp_type_rot_block(ggml_type_i, K);
        const bool use_rot = (rb > 0 && M >= N);
        const bool need_dy_cast = (dy_dtype != eff_tile_dtype);
        const bool need_dx_f32 = (dx_dtype != AMP_DTYPE_F32);
        const bool need_w_f32_unrot = (rb > 0 && !use_rot && eff_tile_dtype != AMP_DTYPE_F32);

        const size_t tile_eb = amp_train::dtype_nbytes(eff_tile_dtype);
        const size_t dy_eb   = amp_train::dtype_nbytes(dy_dtype);
        const size_t dx_eb   = amp_train::dtype_nbytes(dx_dtype);
        const int64_t align_m = (ggml_ait_rate(t) != 0) ? 32 : (amp_train::is_ai_plus_type(t) ? 16 : 1);

        // Shrink n_chunk until at least align_m weight rows fit alongside dx_acc_f32 and dy_cast_buf.
        int64_t n_chunk = std::min<int64_t>(N, 512);
        size_t dx_acc_bytes = 0;
        int64_t m_tile = 0;
        for (;;) {
            dx_acc_bytes = need_dx_f32 ? amp_train::align_up_256((size_t) n_chunk * (size_t) K * 4u) : 0u;
            const size_t rem_bytes = (workspace_bytes > dx_acc_bytes + 1024u) ? (workspace_bytes - dx_acc_bytes - 768u) : 0u;
            const size_t bytes_per_row_w = (size_t) K * (need_w_f32_unrot ? (4u + tile_eb) : tile_eb)
                                         + (need_dy_cast ? (size_t) n_chunk * tile_eb : 0u);
            m_tile = (bytes_per_row_w > 0) ? (int64_t) (rem_bytes / bytes_per_row_w) : 0;
            m_tile = (m_tile / align_m) * align_m;
            if ((m_tile >= align_m && (!need_dx_f32 || dx_acc_bytes * 2u <= workspace_bytes)) || n_chunk <= 1) {
                break;
            }
            n_chunk = std::max<int64_t>(1, n_chunk / 2);
        }
        m_tile = std::min<int64_t>(m_tile, M);
        if (m_tile < align_m) {
            return amp_train::set_err(AMP_ERR_OOM,
                "amp_linear_backward_dx_cuda: workspace %zu B too small for K=%lld align_m=%lld",
                workspace_bytes, (long long) K, (long long) align_m);
        }

        uint8_t * ws = (uint8_t *) dev_workspace;
        float * dx_acc_f32 = need_dx_f32 ? (float *) ws : nullptr;
        ws += dx_acc_bytes;
        const size_t w_f32_bytes = need_w_f32_unrot ? amp_train::align_up_256((size_t) m_tile * (size_t) K * 4u) : 0u;
        float * w_f32_scratch = need_w_f32_unrot ? (float *) ws : nullptr;
        ws += w_f32_bytes;
        const size_t w_buf_bytes = amp_train::align_up_256((size_t) m_tile * (size_t) K * tile_eb);
        void * w_work = ws;
        ws += w_buf_bytes;
        void * dy_cast_buf = need_dy_cast ? (void *) ws : nullptr;

        const uint8_t * slice_base = (const uint8_t *) dev_base + (size_t) slice_idx * slice_bytes;
        const float alpha = 1.0f;
        const cudaDataType_t c_ab = to_cuda_dtype(eff_tile_dtype);

        for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
            const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
            uint8_t * dx_dst = (uint8_t *) dev_dx + (size_t) n0 * (size_t) K * dx_eb;
            float * acc_ptr = need_dx_f32 ? dx_acc_f32 : (float *) dx_dst;

            for (int64_t r0 = 0; r0 < M; r0 += m_tile) {
                const int64_t mt = std::min<int64_t>(m_tile, M - r0);
                if (need_w_f32_unrot) {
                    const amp_status_t dst = launch_dequant_rows_typed<float>(t, slice_base, K, r0, mt, 0, w_f32_scratch, stream);
                    if (dst != AMP_OK) return dst;
                    const amp_status_t fst = launch_fwht_typed(w_f32_scratch, AMP_DTYPE_F32, w_work, eff_tile_dtype, mt, K, rb, 1, stream);
                    if (fst != AMP_OK) return fst;
                } else if (eff_tile_dtype == AMP_DTYPE_F32) {
                    const amp_status_t dst = launch_dequant_rows_typed<float>(t, slice_base, K, r0, mt, use_rot ? 0 : 1, (float *) w_work, stream);
                    if (dst != AMP_OK) return dst;
                } else if (eff_tile_dtype == AMP_DTYPE_F16) {
                    const amp_status_t dst = launch_dequant_rows_typed<half>(t, slice_base, K, r0, mt, use_rot ? 0 : 1, (half *) w_work, stream);
                    if (dst != AMP_OK) return dst;
                } else {
                    const amp_status_t dst = launch_dequant_rows_typed<__nv_bfloat16>(t, slice_base, K, r0, mt, use_rot ? 0 : 1, (__nv_bfloat16 *) w_work, stream);
                    if (dst != AMP_OK) return dst;
                }

                const uint8_t * dy_tile_src = (const uint8_t *) dev_dy + ((size_t) n0 * (size_t) M + (size_t) r0) * dy_eb;
                const void * b_ptr = dy_tile_src;
                int ldb = (int) M;
                if (need_dy_cast) {
                    const amp_status_t cst = launch_cast_2d(dy_tile_src, dy_dtype, M, dy_cast_buf, eff_tile_dtype, mt, nc, mt, stream);
                    if (cst != AMP_OK) return cst;
                    b_ptr = dy_cast_buf;
                    ldb = (int) mt;
                }

                // Column-major cuBLAS backward layout:
                // C[K, Nc] += A @ B where A = W'_tile (lda=K), B = dY_tile (ldb), C = dX'_chunk (ldc=K, FP32)
                const float beta = (r0 == 0) ? 0.0f : 1.0f;
                const cublasStatus_t cb = cublasGemmEx(
                    handle,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    (int) K, (int) nc, (int) mt,
                    &alpha,
                    w_work,  c_ab, (int) K,
                    b_ptr,   c_ab, ldb,
                    &beta,
                    acc_ptr, CUDA_R_32F, (int) K,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (cb != CUBLAS_STATUS_SUCCESS) {
                    return amp_train::set_err(AMP_ERR_CUDA, "amp_linear_backward_dx_cuda: cublasGemmEx failed (%d)", (int) cb);
                }
            }

            if (use_rot) {
                const amp_status_t fst = launch_fwht_typed(acc_ptr, AMP_DTYPE_F32, dx_dst, dx_dtype, nc, K, rb, 1, stream);
                if (fst != AMP_OK) return fst;
            } else if (need_dx_f32) {
                const amp_status_t cst = launch_cast_2d(acc_ptr, AMP_DTYPE_F32, K, dx_dst, dx_dtype, K, nc, K, stream);
                if (cst != AMP_OK) return cst;
            }
        }
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_linear_backward_dx_cuda exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_linear_backward_dx_cuda unknown exception");
    }
}

} // extern "C"

#endif // AMP_TRAIN_HAS_CUDA
