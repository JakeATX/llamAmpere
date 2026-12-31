#pragma once

// Device helpers shared by the GGML_TYPE_AIT5V_U2_512 kernels (ait5v.cu, ait5v-glu.cu, ait5v-igemm.cu).
// NVIDIA only: include after the HIP / MUSA guard.

#include "ggml-ait5v.h"

#include <atomic>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ait5v_kern {

// Smallest shared-memory carveout that preserves the kernel's maximum CTAs/SM (accounting for the
// per-CTA driver SMEM reservation), keeping the remainder of the 128 KiB SRAM as L1 cache for __ldg.
template <typename KernelT>
static inline void set_l1_preserving_carveout(KernelT kern, int threads, std::atomic<uint32_t> & done_mask) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) dev;
    if ((done_mask.load(std::memory_order_acquire) & bit) != 0u) {
        return;
    }
    const void * fn = reinterpret_cast<const void *>(kern);
    (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
    cudaFuncAttributes attr{};
    int ctas_max = 0, smem_sm = 0, reserved = 0;
    if (cudaFuncGetAttributes(&attr, fn) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_max, kern, threads, 0) == cudaSuccess &&
            cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev) == cudaSuccess) {
        const int64_t need = (int64_t) ctas_max * ((int64_t) attr.sharedSizeBytes + (int64_t) reserved);
        if (smem_sm > 0 && need < smem_sm) {
            const int pct = (int) ((need * 100 + smem_sm - 1) / smem_sm);
            (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
            int ctas = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kern, threads, 0) == cudaSuccess && ctas < ctas_max) {
                (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
            }
        }
    }
    done_mask.fetch_or(bit, std::memory_order_release);
}

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

__constant__ static const uint32_t c_k0[4] = {
    AIT5V_K0_0, AIT5V_K0_1, AIT5V_K0_2, AIT5V_K0_3
};

__constant__ static const uint32_t c_k1[4] = {
    AIT5V_K1_0, AIT5V_K1_1, AIT5V_K1_2, AIT5V_K1_3
};

static constexpr int BLK_B    = AIT5V_BLOCK_BYTES;      // 5152 B = 322 x 16 B
static constexpr int SC_OFF   = 0;
static constexpr int CW_OFF   = AIT5V_SCALE_BYTES;      // 32
static constexpr int FW_OFF   = AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES; // 2080

// Bank-conflict-free shared-memory image of one block (SMEM_BLK_B bytes, staged by stage_blk_smem): SC as in global
// memory, CW row r keeps its 8 16 B chunks with chunk u at position u ^ cw_swz(r), FW rows padded to 52 words (row r
// starts at bank 20*r mod 32). cw_swz is a bijection on r & 7 whose values differ in bits 1..2 within each of the row
// sets 0..3 and 4..7, so 16 B loads by 8 rows and 8 B loads by 4 rows x 2 adjacent chunks hit distinct banks.
static constexpr int SMEM_FW_ROW = AIT5V_FINE_ROW_WORDS + 4;
static constexpr int SMEM_BLK_B  = FW_OFF + AIT5V_SLAB_ROWS*SMEM_FW_ROW*4; // 5408

static __host__ __device__ constexpr int cw_swz(int row) {
    return ((row & 3) << 1) | ((row >> 2) & 1);
}

// u32 index of coarse word w (0..31) of row r, relative to the block image
static __host__ __device__ constexpr int smem_cw_word(int row, int w) {
    return CW_OFF/4 + row*AIT5V_COARSE_ROW_WORDS + ((((w >> 2) ^ cw_swz(row)) & 7) << 2) + (w & 3);
}

// u32 index of fine word w (0..47) of row r, relative to the block image
static __host__ __device__ constexpr int smem_fw_word(int row, int w) {
    return FW_OFF/4 + row*SMEM_FW_ROW + w;
}

// image byte offset of 16 B chunk i (0..321) of the global block
static __host__ __device__ constexpr int smem_chunk_off(int i) {
    return i < CW_OFF/16 ? i*16
         : i < FW_OFF/16 ? smem_cw_word((i - CW_OFF/16) >> 3, ((i - CW_OFF/16) & 7) << 2)*4
         :                 smem_fw_word((i - FW_OFF/16)/12, ((i - FW_OFF/16) % 12) << 2)*4;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint32_t ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ void cp_async_cg16(uint32_t sm_addr, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src) : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

static __device__ __forceinline__ int dp4a_u8s8(uint32_t a_u8, uint32_t b_s8, int acc) {
    int out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a_u8), "r"(b_s8), "r"(acc));
    return out;
}

static __device__ __forceinline__ int dp4a_s8s8(uint32_t a_s8, uint32_t b_s8, int acc) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a_s8), "r"(b_s8), "r"(acc));
    return out;
}

template <bool USE_U8_MMA>
static __device__ __forceinline__ void mma_m16n8k32(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (USE_U8_MMA) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

// Compile-time coarse+fine V=4 step decoder (F_BITS in {2, 3, 4}):
//   F_BITS == 3 (AIT5V_U2_512): sc=3, delta=8 (f_sh3 already << 3), q in [0..236], centre=118.0
//   F_BITS == 2 (4-bit slot)  : sc=1, delta=5, q in [0..75], centre=37.5
//   F_BITS == 4 (6-bit slot)  : sc=3, delta=4, q in [0..240], centre=120.0
template <int F_BITS, bool USE_U8_MMA>
static __device__ __forceinline__ uint32_t decode_q4(
        uint32_t w_prev, uint32_t w_cur, uint32_t lane_perm,
        uint32_t k0, uint32_t k1, uint32_t fine_term) {
    const uint32_t st = ptx_prmt(w_prev, w_cur, lane_perm);
    const uint32_t a  = st * k0;
    const uint32_t b  = st * k1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    const uint32_t c  = qa + qb;
    uint32_t q;
    if constexpr (F_BITS == 3) {
        q = c * 3u + fine_term; // fine_term = (f << 3) in bits 3..5
    } else if constexpr (F_BITS == 2) {
        q = c + fine_term * 5u;
    } else {
        q = c * 3u + (fine_term << 2);
    }
    if constexpr (!USE_U8_MMA && F_BITS >= 3) {
        q ^= 0x80808080u;
    }
    return q;
}

template <int F_BITS, bool USE_U8_MMA>
static constexpr __host__ __device__ __forceinline__ float neg_centre_eff() {
    if constexpr (F_BITS == 3) {
        return USE_U8_MMA ? -AIT5V_CENTRE : (128.0f - AIT5V_CENTRE); // -118.0f vs +10.0f
    } else if constexpr (F_BITS == 2) {
        return -37.5f;
    } else {
        return USE_U8_MMA ? -120.0f : 8.0f;
    }
}

// Uniform 2+1 planar fine extraction (zero lane divergence across t in 0..3):
// Returns f << 3 (bits 3..5) for step m = t (lo) and m = t + 4 (hi) of an 8-step group.
static __device__ __forceinline__ void unpack_fine_pair_sh3(
        uint32_t p0, uint32_t p1, uint32_t p2, int t, uint32_t & f_lo_sh3, uint32_t & f_hi_sh3) {
    const int sh2 = t << 1;
    const uint32_t lo0 = ((p0 >> sh2) & 0x03030303u) << 3;
    const uint32_t hi0 = ((p2 >> t)   & 0x01010101u) << 5;
    const uint32_t lo1 = ((p1 >> sh2) & 0x03030303u) << 3;
    const uint32_t hi1 = ((p2 >> (t + 4)) & 0x01010101u) << 5;
    f_lo_sh3 = lo0 | hi0;
    f_hi_sh3 = lo1 | hi1;
}

#endif // __CUDA_ARCH__ >= 800

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint64_t l2_evict_first_pol() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ void cp_async_cg16_ef(uint32_t sm_addr, const void * src, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(sm_addr), "l"(src), "l"(pol) : "memory");
#endif
}

// zero-fills the 16 B destination when !valid (src is not read)
static __device__ __forceinline__ void cp_async_cg16_z(uint32_t sm_addr, const void * src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm_addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

static __device__ __forceinline__ void cp_async_ca4_z(uint32_t sm_addr, const void * src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(sm_addr), "l"(src), "r"(valid ? 4 : 0) : "memory");
}

// cp.async one global block into its SMEM_BLK_B image at sm, 128 threads; tid < 64 copy one extra FW chunk, tid < 2 the scales
static __device__ __forceinline__ void stage_blk_smem(uint32_t sm, const uint8_t * src, int tid, uint64_t pol) {
    constexpr int CW_C = CW_OFF/16;
    constexpr int FW_C = FW_OFF/16;
    cp_async_cg16_ef(sm + (uint32_t) smem_chunk_off(CW_C + tid), src + CW_OFF + tid*16, pol);
    cp_async_cg16_ef(sm + (uint32_t) smem_chunk_off(FW_C + tid), src + FW_OFF + tid*16, pol);
    if (tid < AIT5V_FINE_BYTES/16 - 128) {
        cp_async_cg16_ef(sm + (uint32_t) smem_chunk_off(FW_C + 128 + tid), src + FW_OFF + 2048 + tid*16, pol);
    }
    if (tid < CW_C) {
        cp_async_cg16_ef(sm + (uint32_t) (tid*16), src + tid*16, pol);
    }
}

// fine bits of step m (0..7) of an 8-step group, << 3
static __device__ __forceinline__ uint32_t fine_sh3(uint32_t p0, uint32_t p1, uint32_t p2, int m) {
    const uint32_t lo_w = (m < 4) ? p0 : p1;
    return (((lo_w >> ((m & 3) << 1)) & 0x03030303u) << 3) | (((p2 >> m) & 0x01010101u) << 5);
}
#endif // __CUDA_ARCH__ >= 800

} // namespace ait5v_kern
