#pragma once

#include "autofuse.cuh"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cuda.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

#if defined(GGML_USE_HIP)
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#else
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#if defined(GGML_USE_MUSA)
#define GGML_COMMON_DECL_MUSA
#define GGML_COMMON_IMPL_MUSA
#endif
#endif
#include "ggml-common.h"

#include <array>
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(GGML_USE_HIP)
#include "vendors/hip.h"
#elif defined(GGML_USE_MUSA)
#include "vendors/musa.h"
#else
#include "vendors/cuda.h"
#endif // defined(GGML_USE_HIP)

// GGML_CUDA_VRAM_CAP_MIB test switch (ggml-cuda.cu): memory readers that make decisions use these so a capped run
// sees an N MiB card (total = N, free less the slack above the ceiling). No-op when the switch is off.
void        ggml_cuda_vram_cap_adjust(int physical_device, size_t * free, size_t * total);
cudaError_t ggml_cuda_mem_get_info_capped(size_t * free, size_t * total);

#define STRINGIZE_IMPL(...) #__VA_ARGS__
#define STRINGIZE(...) STRINGIZE_IMPL(__VA_ARGS__)

#define WARP_SIZE 32
#define CUDART_HMAX   11070 // CUDA 11.7, min. ver. for which __hmax and __hmax2 are known to work (may be higher than needed)
#define CUDART_HMASK  12000 // CUDA 12.0, min. ver. for half2 -> uint mask comparisons

#define GGML_CUDA_CC_PASCAL          600
#define GGML_CUDA_CC_DP4A            610 // minimum compute capability for __dp4a, an intrinsic for byte-wise dot products
#define GGML_CUDA_CC_VOLTA           700
#define GGML_CUDA_CC_TURING          750
#define GGML_CUDA_CC_AMPERE          800
#define GGML_CUDA_CC_AMPERE_GA10X    860
#define GGML_CUDA_CC_ORIN            870
#define GGML_CUDA_CC_ADA_LOVELACE    890
#define GGML_CUDA_CC_HOPPER          900
// While BW spans CC 1000, 1100 & 1200, we are integrating Tensor Core instructions available to 1200 family, see
// https://docs.nvidia.com/cutlass/media/docs/cpp/blackwell_functionality.html#blackwell-sm120-gemms
#define GGML_CUDA_CC_BLACKWELL       1200
#define GGML_CUDA_CC_DGX_SPARK       1210
#define GGML_CUDA_CC_RUBIN           1300
#define GGML_CUDA_CC_OFFSET_AMD      0x1000000
#define GGML_CUDA_CC_OFFSET_MTHREADS 0x0100000
#define GGML_CUDA_CC_IS_NVIDIA(cc)   (cc < GGML_CUDA_CC_OFFSET_MTHREADS)

// AMD
// GCN/CDNA, wave size is 64
#define GGML_CUDA_CC_GCN4       (GGML_CUDA_CC_OFFSET_AMD + 0x803)  // Tonga, Fiji, Polaris, minimum for fast fp16
#define GGML_CUDA_CC_VEGA       (GGML_CUDA_CC_OFFSET_AMD + 0x900)  // Vega56/64, minimum for fp16 dual issue
#define GGML_CUDA_CC_VEGA20     (GGML_CUDA_CC_OFFSET_AMD + 0x906)  // MI50/Radeon VII, minimum for dp4a
#define GGML_CUDA_CC_GFX909     (GGML_CUDA_CC_OFFSET_AMD + 0x909)  // GCN APU
#define GGML_CUDA_CC_GFX90C     (GGML_CUDA_CC_OFFSET_AMD + 0x90c)  // GCN APU
#define GGML_CUDA_CC_CDNA1      (GGML_CUDA_CC_OFFSET_AMD + 0x908)  // MI100, minimum for MFMA, acc registers
#define GGML_CUDA_CC_CDNA2      (GGML_CUDA_CC_OFFSET_AMD + 0x90a)  // MI210 (gfx90a), minimum acc register renaming
#define GGML_CUDA_CC_CDNA3      (GGML_CUDA_CC_OFFSET_AMD + 0x942)  // MI300
#define GGML_CUDA_CC_CDNA4      (GGML_CUDA_CC_OFFSET_AMD + 0x950)  // MI350X/MI355X

// RDNA removes MFMA, dp4a, xnack, acc registers, wave size is 32
#define GGML_CUDA_CC_RDNA1      (GGML_CUDA_CC_OFFSET_AMD + 0x1010) // RX 5000
#define GGML_CUDA_CC_RDNA2      (GGML_CUDA_CC_OFFSET_AMD + 0x1030) // RX 6000, minimum for dp4a
#define GGML_CUDA_CC_RDNA3      (GGML_CUDA_CC_OFFSET_AMD + 0x1100) // RX 7000, minimum for WMMA
#define GGML_CUDA_CC_RDNA3_5    (GGML_CUDA_CC_OFFSET_AMD + 0x1150) // AI 370, AI Max 395 laptops.
#define GGML_CUDA_CC_RDNA4_M    (GGML_CUDA_CC_OFFSET_AMD + 0x1170) // gfx117X
#define GGML_CUDA_CC_RDNA4      (GGML_CUDA_CC_OFFSET_AMD + 0x1200) // RX 9000

#define GGML_CUDA_CC_IS_AMD(cc)     (cc >= GGML_CUDA_CC_OFFSET_AMD)
#define GGML_CUDA_CC_IS_RDNA(cc)    (cc >= GGML_CUDA_CC_RDNA1)
#define GGML_CUDA_CC_IS_RDNA1(cc)   (cc >= GGML_CUDA_CC_RDNA1 && cc < GGML_CUDA_CC_RDNA2)
#define GGML_CUDA_CC_IS_RDNA2(cc)   (cc >= GGML_CUDA_CC_RDNA2 && cc < GGML_CUDA_CC_RDNA3)
#define GGML_CUDA_CC_IS_RDNA3_0(cc) (cc >= GGML_CUDA_CC_RDNA3 && cc < GGML_CUDA_CC_RDNA3_5)
#define GGML_CUDA_CC_IS_RDNA3_5(cc) (cc >= GGML_CUDA_CC_RDNA3_5 && cc < GGML_CUDA_CC_RDNA4_M)
#define GGML_CUDA_CC_IS_RDNA3(cc)   (GGML_CUDA_CC_IS_RDNA3_0(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc))
#define GGML_CUDA_CC_IS_RDNA4_M(cc) (cc >= GGML_CUDA_CC_RDNA4_M && cc < GGML_CUDA_CC_RDNA4)
#define GGML_CUDA_CC_IS_RDNA4(cc)   (cc >= GGML_CUDA_CC_RDNA4)
#define GGML_CUDA_CC_IS_GCN_APU(cc) ((cc) == GGML_CUDA_CC_GFX909 || (cc) == GGML_CUDA_CC_GFX90C)
#define GGML_CUDA_CC_IS_GCN(cc)     ((cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_CDNA1) || GGML_CUDA_CC_IS_GCN_APU(cc))
#define GGML_CUDA_CC_IS_CDNA(cc)    (!GGML_CUDA_CC_IS_GCN_APU(cc) && cc >= GGML_CUDA_CC_CDNA1 && cc < GGML_CUDA_CC_RDNA1)
#define GGML_CUDA_CC_IS_CDNA1(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA1 && cc < GGML_CUDA_CC_CDNA2)
#define GGML_CUDA_CC_IS_CDNA2(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA2 && cc < GGML_CUDA_CC_CDNA3)
#define GGML_CUDA_CC_IS_CDNA3(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA3 && cc < GGML_CUDA_CC_CDNA4)
#define GGML_CUDA_CC_IS_CDNA4(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA4 && cc < GGML_CUDA_CC_RDNA1)

// Moore Threads
#define MUSART_HMASK 40300 // MUSA rc4.3, min. ver. for half2 -> uint mask comparisons

#define GGML_CUDA_CC_QY1 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x210) // MTT S80, MTT S3000
#define GGML_CUDA_CC_QY2 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x220) // MTT S4000
#define GGML_CUDA_CC_PH1 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x310) // MTT S5000

#define GGML_CUDA_CC_IS_MTHREADS(cc) (cc >= GGML_CUDA_CC_OFFSET_MTHREADS && cc < GGML_CUDA_CC_OFFSET_AMD)
#define GGML_CUDA_CC_IS_QY1(cc)      (cc >= GGML_CUDA_CC_QY1 && cc < GGML_CUDA_CC_QY2)
#define GGML_CUDA_CC_IS_QY2(cc)      (cc >= GGML_CUDA_CC_QY2 && cc < GGML_CUDA_CC_PH1)
#define GGML_CUDA_CC_IS_PH1(cc)      (cc >= GGML_CUDA_CC_PH1)

#if !defined(GGML_USE_HIP) && (defined(GGML_USE_MUSA) || CUDART_VERSION >= 11070)
#    define GGML_CUDA_USE_CUB
#endif  // !defined(GGML_USE_HIP) && (defined(GGML_USE_MUSA) || CUDART_VERSION >= 11070)

// PDL host-side support (cudaLaunchKernelEx) requires CUDART >= 11.8.
// However, this has been bugged in CTK < 12.3 for MSVC builds, see
// https://github.com/ggml-org/llama.cpp/pull/22522#discussion_r3302393293
// __CUDA_ARCH__  is undefined in host passes; GPU arch check happens in device-side code.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && \
    (CUDART_VERSION >= 12030 || (!(defined(_MSC_VER) && !defined(__clang__)) && CUDART_VERSION >= 11080))
#    define GGML_CUDA_USE_PDL
#endif  // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUDART_VERSION >= 12030 || (!(defined(_MSC_VER) && !defined(__clang__)) && CUDART_VERSION >= 11080))

static __device__ __forceinline__ void ggml_cuda_syncwarp() {
#ifndef GGML_USE_HIP
    __syncwarp();
#endif // GGML_USE_HIP
}

static __device__ __forceinline__ void ggml_cuda_prefetch_l2(const void * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
    GGML_UNUSED(p);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __device__ __forceinline__ void ggml_cuda_pdl_sync() {
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    cudaGridDependencySynchronize();
#endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

static __device__ __forceinline__ void ggml_cuda_pdl_lc() {
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    cudaTriggerProgrammaticLaunchCompletion();
#endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

#ifdef __CUDA_ARCH_LIST__
constexpr bool ggml_cuda_has_arch_impl(int) {
    return false;
}

template<class ... Archs>
constexpr bool ggml_cuda_has_arch_impl(const int arch, const int first, Archs... rest) {
    return arch == first || ggml_cuda_has_arch_impl(arch, rest...);
}

constexpr bool ggml_cuda_has_arch(const int arch) {
    return ggml_cuda_has_arch_impl(arch, __CUDA_ARCH_LIST__);
}

constexpr int ggml_cuda_highest_compiled_arch_impl(const int /*arch*/, const int cur) {
    if (cur == 0) {
        return -1;
    }
    return cur;
}

template<class ... Archs>
constexpr int ggml_cuda_highest_compiled_arch_impl(const int arch, const int cur, const int first, Archs... rest) {
    if (first <= arch && first > cur) {
        return ggml_cuda_highest_compiled_arch_impl(arch, first, rest...);
    } else {
        return ggml_cuda_highest_compiled_arch_impl(arch, cur, rest...);
    }
}

constexpr int ggml_cuda_highest_compiled_arch(const int arch) {
    return ggml_cuda_highest_compiled_arch_impl(arch, 0, __CUDA_ARCH_LIST__);
}
#else
static int ggml_cuda_highest_compiled_arch(const int arch) {
    return arch;
}
#endif // __CUDA_ARCH_LIST__

// ---------------------------------------------------------------------------------------------------------

#define MATRIX_ROW_PADDING 512 // last row of quant. matrices is a multiple of this to avoid out-of-bounds memory accesses

#define GGML_CUDA_MAX_STREAMS 8

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg);

#define CUDA_CHECK_GEN(err, success, error_fn)                                      \
     do {                                                                           \
        auto err_ = (err);                                                          \
        if (err_ != (success)) {                                                    \
            ggml_cuda_error(#err, __func__, __FILE__, __LINE__, error_fn(err_));    \
        }                                                                           \
    } while (0)

#define CUDA_CHECK(err) CUDA_CHECK_GEN(err, cudaSuccess, cudaGetErrorString)


#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

#if !defined(GGML_USE_HIP)
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes)                                                       \
        do {                                                                                                   \
            static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = { false };                         \
            const int   id                                                = ggml_cuda_get_device();            \
            if (!shared_memory_limit_raised[id]) {                                                             \
                CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes)); \
                shared_memory_limit_raised[id] = true;                                                         \
            }                                                                                                  \
        } while (0)
#else
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes) \
        do {                                             \
            GGML_UNUSED(nbytes);                         \
        } while (0)
#endif // !defined(GGML_USE_HIP)

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
#define GGML_CUDA_ASSUME(x) __builtin_assume(x)
#else
#define GGML_CUDA_ASSUME(x)
#endif // CUDART_VERSION >= 11010

#if (!defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)) || (defined(GGML_USE_HIP) && !defined(GGML_HIP_NO_VMM))
#define GGML_USE_VMM
#endif // (!defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)) || (defined(GGML_USE_HIP) && !defined(GGML_HIP_NO_VMM))

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
#define FP16_AVAILABLE
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL

#if defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610 && __CUDA_ARCH__ != 600
#define FAST_FP16_AVAILABLE
#endif // defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610

#if defined(GGML_USE_HIP) && defined(CDNA) && !defined(GGML_HIP_NO_MMQ_MFMA)
#define AMD_MFMA_AVAILABLE
#endif // defined(GGML_USE_HIP) && defined(CDNA) && !defined(GGML_HIP_NO_MMQ_MFMA)

#if defined(GGML_USE_HIP) && (defined(RDNA4) || defined(RDNA4_M))
#define AMD_WMMA_128B_AVAILABLE
#endif // defined(GGML_USE_HIP) && (defined(RDNA4) || defined(RDNA4_M))

#if defined(GGML_USE_HIP) && defined(RDNA3)
#define AMD_WMMA_256B_AVAILABLE
#endif // defined(GGML_USE_HIP) && defined(RDNA3)

#if defined(AMD_WMMA_128B_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)
#define AMD_WMMA_AVAILABLE
#endif // defined(AMD_WMMA_128B_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)

// The Volta instructions are in principle available on Turing or newer but they are effectively unusable:
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
#define VOLTA_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
#define TURING_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define AMPERE_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL && __CUDA_ARCH__ < GGML_CUDA_CC_RUBIN
#    define BLACKWELL_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define CP_ASYNC_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

#if !defined(GGML_CUDA_NO_FA) && !(defined(GGML_USE_MUSA) && __MUSA_ARCH__ < 220)
#define FLASH_ATTN_AVAILABLE
#endif // !defined(GGML_CUDA_NO_FA) && !(defined(GGML_USE_MUSA) && __MUSA_ARCH__ < 220)

static bool fp16_available(const int cc) {
    return ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_PASCAL ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_PH1);
}

static bool fast_fp16_available(const int cc) {
    return GGML_CUDA_CC_IS_AMD(cc) ||
        (GGML_CUDA_CC_IS_NVIDIA(cc) && fp16_available(cc) && ggml_cuda_highest_compiled_arch(cc) != 610 && ggml_cuda_highest_compiled_arch(cc) != 600) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && fp16_available(cc));
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fast_fp16_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc != 610 && cc != 600) || GGML_CUDA_CC_IS_AMD(cc) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_QY2);
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fp16_mma_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA) ||
        GGML_CUDA_CC_IS_CDNA(cc) || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA4(cc) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_QY2);
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fast_bf16_hardware_available(const int cc) {
        return (GGML_CUDA_CC_IS_AMD(cc) && (cc >= GGML_CUDA_CC_RDNA3 || GGML_CUDA_CC_IS_CDNA(cc)))
            || (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE);
}

static bool bf16_mma_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) ||
        GGML_CUDA_CC_IS_CDNA(cc) || cc >= GGML_CUDA_CC_RDNA3 ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_PH1);
}

static bool fp32_mma_hardware_available(const int cc) {
    return GGML_CUDA_CC_IS_CDNA(cc);
}

static bool amd_mfma_available(const int cc) {
#if !defined(GGML_HIP_NO_MMQ_MFMA)
    return GGML_CUDA_CC_IS_CDNA(cc);
#else
    return false;
#endif //!defined(GGML_HIP_NO_MMQ_MFMA)
}

static bool amd_wmma_available(const int cc) {
    return GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

static bool volta_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_VOLTA;
}

static bool turing_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING;
}

static bool ampere_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

static bool cp_async_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

static bool blackwell_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_BLACKWELL &&
           ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_RUBIN;
}

static bool fp8_mma_hardware_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE && cc < GGML_CUDA_CC_RUBIN;
}

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static constexpr __device__ int ggml_cuda_get_physical_warp_size() {
#if defined(GGML_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
    return 64;
#else
    return 32;
#endif // defined(GGML_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
}

// Maximum number of bytes that can be copied in a single instruction.
static constexpr __device__ int ggml_cuda_get_max_cpy_bytes() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return 16;
#else
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    return 16;
#else
    return 8;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}


[[noreturn]]
static __device__ void no_device_code(
    const char * file_name, const int line, const char * function_name, const int arch, const char * arch_list) {

#if defined(GGML_USE_HIP)
    printf("%s:%d: ERROR: HIP kernel %s has no device code compatible with HIP arch %d.\n",
           file_name, line, function_name, arch);
    GGML_UNUSED(arch_list);
#else
    printf("%s:%d: ERROR: CUDA kernel %s has no device code compatible with CUDA arch %d. ggml-cuda.cu was compiled for: %s\n",
           file_name, line, function_name, arch, arch_list);
#endif // defined(GGML_USE_HIP)
    __trap();

    GGML_UNUSED(no_device_code); // suppress unused function warning
}

#ifdef __CUDA_ARCH__
#define NO_DEVICE_CODE no_device_code(__FILE__, __LINE__, __FUNCTION__, __CUDA_ARCH__, STRINGIZE(__CUDA_ARCH_LIST__))
#else
#define NO_DEVICE_CODE //GGML_ABORT("NO_DEVICE_CODE not valid in host code.")
#endif // __CUDA_ARCH__

// The compiler is always able to unroll loops if they contain continue expressions.
// In such cases loop unrolling can still be achieved via recursion:
template <int n>
struct ggml_cuda_unroll {
    template <typename Func, typename... Args>
    __device__ void operator()(const Func & f, Args... args) const {
        f(n - 1, args...);
        ggml_cuda_unroll<n - 1>{}(f, args...);
    }
};

template <>
struct ggml_cuda_unroll<1> {
    template <typename Func, typename... Args>
    __device__ void operator()(const Func & f, Args... args) const {
        f(0, args...);
    }
};

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_sum(int x) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return __reduce_add_sync(0xffffffff, x);
#else
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, width);
    }
    return x;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, width);
    }
    return x;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float2 warp_reduce_sum(float2 a) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        a.x += __shfl_xor_sync(0xffffffff, a.x, offset, width);
        a.y += __shfl_xor_sync(0xffffffff, a.y, offset, width);
    }
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_sum(half2 a) {
#ifdef FP16_AVAILABLE
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        a = __hadd2(a, __shfl_xor_sync(0xffffffff, a, offset, width));
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_all(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return __all_sync(0xffffffff, x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = __shfl_xor_sync(0xffffffff, x, offset, width) && x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_any(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return __any_sync(0xffffffff, x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = __shfl_xor_sync(0xffffffff, x, offset, width) || x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_max(float x) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, width));
    }
    return x;
}

template<typename T, int width = WARP_SIZE>
static __device__ __forceinline__ T warp_prefix_inclusive_sum(T x) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const T t = __shfl_up_sync(0xffffffff, x, offset, width);
        if (lane_id >= offset) {
            x += t;
        }
    }
    return x;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float2 warp_prefix_inclusive_sum(float2 a) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const float t_x = __shfl_up_sync(0xffffffff, a.x, offset, width);
        const float t_y = __shfl_up_sync(0xffffffff, a.y, offset, width);
        if (lane_id >= offset) {
            a.x += t_x;
            a.y += t_y;
        }
    }
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_prefix_inclusive_sum(half2 a) {
#ifdef FP16_AVAILABLE
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const half2 t = __shfl_up_sync(0xffffffff, a, offset, width);
        if (lane_id >= offset) {
            a = __hadd2(a, t);
        }
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

enum class block_reduce_method {
    MAX,
    SUM,
};

template<block_reduce_method method_t, typename T>
struct block_reduce_policy;

template <typename T, typename... Ts>
inline constexpr bool is_any = (std::is_same_v<T, Ts> || ...);

template<typename...>
inline constexpr bool ggml_cuda_dependent_false_v = false;

template <typename T> struct block_reduce_policy<block_reduce_method::SUM, T> {
    static __device__ T reduce(T val) {
        if constexpr(is_any<T, float, float2, half2, int>) {
            return warp_reduce_sum(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return 0.0f;
        } else if constexpr (std::is_same_v<T, float2>) {
            return make_float2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, int>) {
            return 0;
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }
};

template <typename T> struct block_reduce_policy<block_reduce_method::MAX, T> {
    static __device__ T reduce(T val) {
        if constexpr (is_any<T, float, half2>) {
            return warp_reduce_max(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return -INFINITY;
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(-INFINITY, -INFINITY);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }
};

template <block_reduce_method reduce_method_t, const unsigned int block_size_template = 0, typename T>
static __device__ T block_reduce(T val, [[maybe_unused]] T * shared_vals) {
    // for multi-warp reductions, callers must not reuse shared_vals until all reads from this invocation have completed
    val                           = block_reduce_policy<reduce_method_t, T>::reduce(val);
    const unsigned int block_size = block_size_template == 0 ? blockDim.x : block_size_template;
    if (block_size > WARP_SIZE) {
        assert((block_size <= 1024) && (block_size % WARP_SIZE) == 0);
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            shared_vals[warp_id] = val;
        }
        __syncthreads();
        val = block_reduce_policy<reduce_method_t, T>::sentinel();
        if (lane_id < (static_cast<int>(block_size) / WARP_SIZE)) {
            val = shared_vals[lane_id];
        }
        return block_reduce_policy<reduce_method_t, T>::reduce(val);
    }

    return val;
}

static __device__ __forceinline__ half ggml_cuda_hmax(const half a, const half b) {
#ifdef FP16_AVAILABLE

#if !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX
    return __float2half(fmaxf(__half2float(a), __half2float(b)));
#else
    return __hmax(a, b);
#endif // !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX

#else
   NO_DEVICE_CODE;
   GGML_UNUSED(b);
   return a;
#endif // FP16_AVAILABLE
}

static __device__ __forceinline__ half2 ggml_cuda_hmax2(const half2 a, const half2 b) {
#if defined(GGML_USE_HIP)
    return half2(__hmax(a.x, b.x), __hmax(a.y, b.y));
#elif CUDART_VERSION >= CUDART_HMAX
    return __hmax2(a, b);
#else
    half2 ret;
    reinterpret_cast<half&>(ret.x) = __float2half(fmaxf( __low2float(a),  __low2float(b)));
    reinterpret_cast<half&>(ret.y) = __float2half(fmaxf(__high2float(a), __high2float(b)));
    return ret;
#endif
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_max(half2 x) {
#pragma unroll
   for (int offset = width/2; offset > 0; offset >>= 1) {
       x = ggml_cuda_hmax2(x, __shfl_xor_sync(0xffffffff, x, offset, width));
   }
   return x;
}

#if (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || \
    (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)
static __device__ __forceinline__ uint32_t __hgt2_mask(const half2 a, const half2 b) {
    const uint32_t mask_low  = 0x0000FFFF * (float( __low2half(a)) > float( __low2half(b)));
    const uint32_t mask_high = 0xFFFF0000 * (float(__high2half(a)) > float(__high2half(b)));
    return mask_low | mask_high;
}
#endif // (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)

static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
#if defined(GGML_USE_HIP)
#if defined(CDNA) || defined(RDNA2) || defined(__gfx906__)
    c = __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    c = __builtin_amdgcn_sudot4( true, a, true, b, c, false);
#elif defined(RDNA1) || defined(__gfx900__)
    int tmp1;
    int tmp2;
    asm("\n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        "
        : "+v"(c), "=&v"(tmp1), "=&v"(tmp2)
        : "v"(a), "v"(b)
    );
#else
    const int8x4_t va = reinterpret_cast<const int8x4_t&>(a);
    const int8x4_t vb = reinterpret_cast<const int8x4_t&>(b);
    c += va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
    return c;

#else // defined(GGML_USE_HIP)

#if __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)
    return __dp4a(a, b, c);
#else // __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)
    const int8_t * a8 = (const int8_t *) &a;
    const int8_t * b8 = (const int8_t *) &b;
    return c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3];
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)

#endif // defined(GGML_USE_HIP)
}

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const float v, const float u) {
    acc += v*u;
}

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const float2 v, const float2 u) {
    acc += v.x*u.x;
    acc += v.y*u.y;
}

#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4) || defined(__gfx906__) || defined(CDNA))
#define V_DOT2_F32_F16_AVAILABLE
#endif // defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4) || defined(__gfx906__) || defined(CDNA))

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const half2 v, const half2 u) {
#ifdef V_DOT2_F32_F16_AVAILABLE
    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(v), "v"(u));
#else
#ifdef FAST_FP16_AVAILABLE
    const float2 tmp = __half22float2(v*u);
    acc += tmp.x + tmp.y;
#else
    const float2 tmpv = __half22float2(v);
    const float2 tmpu = __half22float2(u);
    acc += tmpv.x * tmpu.x;
    acc += tmpv.y * tmpu.y;
#endif // FAST_FP16_AVAILABLE
#endif // V_DOT2_F32_F16_AVAILABLE
}

static __device__ __forceinline__ void ggml_cuda_mad(half2 & acc, const half2 v, const half2 u) {
#ifdef FAST_FP16_AVAILABLE
    acc += v*u;
#else
    const float2 tmpv = __half22float2(v);
    const float2 tmpu = __half22float2(u);
    float2 tmpacc = __half22float2(acc);
    tmpacc.x += tmpv.x * tmpu.x;
    tmpacc.y += tmpv.y * tmpu.y;
    acc = make_half2(tmpacc.x, tmpacc.y);
#endif // FAST_FP16_AVAILABLE
}

// Aligned memory transfers of 8/16 bytes can be faster than 2 transfers with 4 bytes, especially on AMD.
// Important: do not use this function if dst and src both point at registers.
//     Due to the strict aliasing rule the compiler can do incorrect optimizations if src and dst have different types.
//     The function is intended for copies between registers and SRAM/VRAM to make the compiler emit the right instructions.
//     If dst and src point at different address spaces then they are guaranteed to not be aliased.
template <int nbytes, int alignment = 0>
static __device__ __forceinline__ void ggml_cuda_memcpy_1(void * __restrict__ dst, const void * __restrict__ src) {
    static_assert(
        nbytes <= ggml_cuda_get_max_cpy_bytes() || alignment == 0,
        "You are misusing the alignment parameter for ggml_cuda_memcpy_1. "
        "The intent is for the parameter is only as a workaround if either one of the pointers is not properly aligned. "
        "If you use it to do more bytes per copy than ggml_cuda_max_cpy_bytes() the reads and writes may not be coalesced. "
        "Call ggml_cuda_memcpy_1 in a loop instead.");
    if constexpr (alignment != 0) {
        static_assert(nbytes % alignment == 0, "bad alignment");
    }
    constexpr int nb_per_cpy = alignment == 0 ? nbytes : alignment;

#pragma unroll
    for (int i = 0; i < nbytes/nb_per_cpy; ++i) {
        if constexpr (nb_per_cpy == 1) {
            ((char *) dst)[i] = ((const char *) src)[i];
        } else if constexpr (nb_per_cpy == 2) {
            ((short *) dst)[i] = ((const short *) src)[i];
        } else if constexpr (nb_per_cpy == 4) {
            ((int *) dst)[i] = ((const int *) src)[i];
        } else if constexpr (nb_per_cpy == 8) {
            ((int2 *) dst)[i] = ((const int2 *) src)[i];
        } else if constexpr (nb_per_cpy == 16) {
            ((int4 *) dst)[i] = ((const int4 *) src)[i];
        } else {
            static_assert(nbytes == 0 && nbytes == -1, "bad nbytes");
        }
    }
}

static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
#if CUDART_VERSION >= 12080
    const nv_bfloat16 e = __nv_cvt_e8m0_to_bf16raw(x);
    return (float) e;
#else
    uint32_t bits;
    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
#endif // CUDART_VERSION >= 12050
}

static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32(uint8_t x) {
#if defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE) && HIP_VERSION >= 60200000
    // ROCm does not support fp8 in software on devices with fp8 hardware,
    // but CDNA3 supports only e4m3_fnuz (no inf). CDNA4 (gfx950) uses standard e4m3fn.
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __hip_fp8_e4m3_fnuz xf = *reinterpret_cast<const __hip_fp8_e4m3_fnuz *>(&bits);
    return static_cast<float>(xf) / 2;
#elif defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 900
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __nv_fp8_e4m3 xf = *reinterpret_cast<const __nv_fp8_e4m3 *>(&bits);
    return static_cast<float>(xf) / 2;
#elif !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Branchless, bit-exact UE4M3 -> FP32 (* 0.5 for kvalues_mxfp4 2x convention) on SM < 9.0 (e.g. SM 8.6):
    //   x == 0x7F -> 0.0f (NaN mapped to 0, matching CPU ggml_ue4m3_to_fp32 across all 256 uint8_t values).
    //   bits = (x & 0x7F) << 20 places UE4M3 exp in FP32 exp[3:0] and man in FP32 man[22:20]:
    //     exp == 0 (subnormal): FP32 subnormal man * 2^-129; * 2^119 = man * 2^-10
    //     exp >= 1 (normal):    FP32 normal (1 + man/8) * 2^(exp - 127); * 2^119 = (1 + man/8) * 2^(exp - 8)
    //   Explicit PTX mul.rn.f32 (no .ftz) preserves FP32 subnormals even under -use_fast_math
    //   and executes on the full-rate FP32 FMA pipe (5 SASS insns total, 0 BRA, 0 MUFU).
    const uint32_t ux   = x;
    const uint32_t bits = (ux == 0x7Fu) ? 0u : ((ux << 20) & 0x07F00000u);
    float out;
    asm("mul.rn.f32 %0, %1, 0f7B000000;" : "=f"(out) : "f"(__uint_as_float(bits))); // 0x7B000000 == 2^119
    return out;
#else
    // Portable branchless FP16-convert fallback for non-CDNA3 HIP / MUSA (cvt.f32.f16 preserves FP16 subnormals):
    //   FP16((x & 0x7F) << 7) = raw_ue4m3(x) * 2^-8 = (raw_ue4m3(x) / 2) * 2^-7; multiply by 128.0f (2^7).
    const uint32_t ux = x;
    const uint32_t u  = (ux == 0x7Fu) ? 0u : (ux & 0x7Fu);
    return __half2float(__ushort_as_half((uint16_t)(u << 7))) * 128.0f;
#endif
}

// Extract and decode byte `sub` (0..3, compile-time template parameter) from a packed uint32_t of UE4M3 scales.
// Avoids intermediate byte-extraction shifts before shifting into FP32 bit position 20..26.
template <int sub>
static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32_packed(uint32_t packed) {
    static_assert(sub >= 0 && sub <= 3, "sub must be in 0..3");
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(FP8_AVAILABLE) || __CUDA_ARCH__ < 900)
    constexpr uint32_t mask_b = 0xFFu << (8 * sub);
    constexpr uint32_t nan_b  = 0x7Fu << (8 * sub);
    uint32_t shifted;
    if constexpr (sub == 0) {
        shifted = (packed << 20) & 0x07F00000u;
    } else if constexpr (sub == 1) {
        shifted = (packed << 12) & 0x07F00000u;
    } else if constexpr (sub == 2) {
        shifted = (packed << 4)  & 0x07F00000u;
    } else {
        shifted = (packed >> 4)  & 0x07F00000u;
    }
    const uint32_t bits = ((packed & mask_b) == nan_b) ? 0u : shifted;
    float out;
    asm("mul.rn.f32 %0, %1, 0f7B000000;" : "=f"(out) : "f"(__uint_as_float(bits))); // 2^119
    return out;
#else
    return ggml_cuda_ue4m3_to_fp32((uint8_t) (packed >> (8 * sub)));
#endif
}

// GGML_CUDA_LOWBIT_INK=0 (runtime kill switch): the NVFP4 MoE kernels (nvfp4moe / nvfp4mt) and k_ait_mmq launch their
// int/v0.8-cand variants. Unset or 1 = the in-kernel lowbit swaps (default). Defined in nvfp4moe.cu.
bool ggml_cuda_lowbit_ink();

static __host__ __device__ __forceinline__ float ggml_cuda_f8_e4m3_to_fp32(uint8_t x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    __nv_fp8_e4m3 xf;
    xf.__x = x;
    return static_cast<float>(xf);
#else
    const uint8_t magnitude = x & 0x7F;
    if (magnitude == 0x7F) {
        return NAN;
    }

    const int exp = (magnitude >> 3) & 0x0F;
    const int man = magnitude & 0x07;
    float value;
    if (exp == 0) {
        value = ldexpf((float) man, -9);
    } else {
        value = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return x & 0x80 ? -value : value;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __host__ __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_f8_e4m3(float x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#elif !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__MUSA_ARCH__)
    // ggml_cuda_cast also runs on the host, where __float2int_rn is not available.
    return ggml_fp32_to_f8_e4m3(x);
#else
    const uint8_t sign = signbit(x) ? 0x80 : 0;
    x = fabsf(x);

    if (isnan(x)) {
        return sign | 0x7F;
    }
    if (x == 0.0f) {
        return sign;
    }
    if (isinf(x) || x >= 448.0f) {
        return sign | 0x7E;
    }
    if (x < 0.015625f) {
        return sign | (uint8_t) __float2int_rn(x * 512.0f);
    }

    int exp;
    const float mantissa = frexpf(x, &exp) * 2.0f;
    int encoded_exp = exp + 6;
    int encoded_man = __float2int_rn((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return sign | 0x7E;
    }
    return sign | (uint8_t) (encoded_exp << 3) | (uint8_t) encoded_man;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_ue4m3(float x) {
#if defined(BLACKWELL_MMA_AVAILABLE) // This is used for NVFP4 subblock scale quantizations only
    if (!(x > 0.0f)) {
        return 0;
    }
    const __nv_fp8_e4m3 xf(x);
    return xf.__x;
#else
     GGML_UNUSED(x);
     NO_DEVICE_CODE; // Used only for NVFP4 Scales for Activations, only for Blackwell
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

__device__ __forceinline__ uint8_t ggml_cuda_float_to_fp4_e2m1(float x, float e) {
    const uint8_t sign_bit = (x < 0.0f) << 3;
    float         ax       = fabsf(x) * e;

    // Positive LUT
    static constexpr float pos_lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

    int   best_i   = 0;
    float best_err = fabsf(ax - pos_lut[0]);

#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const float err = fabsf(ax - pos_lut[i]);
        if (err < best_err) {
            best_err = err;
            best_i   = i;
        }
    }

    return static_cast<uint8_t>(best_i | sign_bit);
}

// See https://gmplib.org/~tege/divcnst-pldi94.pdf figure 4.1.
// Precompute mp (m' in the paper) and L such that division
// can be computed using a multiply (high 32b of 64b result)
// and a shift:
//
// n/d = (mulhi(n, mp) + n) >> L;
static const uint3 init_fastdiv_values(uint64_t d_64) {
    GGML_ASSERT(d_64 != 0);
    GGML_ASSERT(d_64 <= std::numeric_limits<uint32_t>::max());

    uint32_t d = (uint32_t)d_64;

    // compute L = ceil(log2(d));
    uint32_t L = 0;
    while (L < 32 && (uint32_t{ 1 } << L) < d) {
        L++;
        if (L == 32) {
            // Shifting uint32_t by 32 to the right is undefined behavior.
            // On NVIDIA it will produce 0.
            // On AMD the value by which is shifted is masked with & 31 so it is shifting by 0 bits.
            GGML_ABORT("undefined behavior in fastdiv");
        }
    }

    uint32_t mp = (uint32_t) ((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << L) - d) / d + 1);
    // pack divisor as well to reduce error surface
    return make_uint3(mp, L, d);
}

static __device__ __forceinline__ uint32_t fastdiv(uint32_t n, const uint3 fastdiv_values) {
    // expects fastdiv_values to contain <mp, L, divisor> in <x, y, z>
    // fastdiv_values.z is unused and optimized away by the compiler.
    // Compute high 32 bits of n * mp
    const uint32_t hi = __umulhi(n, fastdiv_values.x);
    // add n, apply bit shift
    return (hi + n) >> fastdiv_values.y;
}

static __device__ __forceinline__ uint32_t fastmodulo(uint32_t n, const uint3 fastdiv_values) {
    // expects  fastdiv_values to contain <mp, L, divisor> in <x, y, z> (see init_fastdiv_values)
    return n - fastdiv(n, fastdiv_values) * fastdiv_values.z;
}

// Calculate both division and modulo at once, returns <n/divisor, n%divisor>
static __device__ __forceinline__ uint2 fast_div_modulo(uint32_t n, const uint3 fastdiv_values) {
    // expects  fastdiv_values to contain <mp, L, divisor> in <x, y, z> (see init_fastdiv_values)
    const uint32_t div_val = fastdiv(n, fastdiv_values);
    const uint32_t mod_val = n - div_val * fastdiv_values.z;
    return make_uint2(div_val, mod_val);
}

typedef void (*dequantize_kernel_t)(const void * vx, const int64_t ib, const int iqs, float2 & v);

template<typename dst_t>
using dequantize_kq_t = void (*)(const void * vx, const int64_t ib, dst_t * y, const int tid);

static __device__ __forceinline__ float get_alibi_slope(
    const float max_bias, const uint32_t h, const uint32_t n_head_log2, const float m0, const float m1
) {
    if (max_bias <= 0.0f) {
        return 1.0f;
    }
    const float base = h < n_head_log2 ? m0 : m1;
    const int   exph = h < n_head_log2 ? h + 1 : 2*(h - n_head_log2) + 1;

    return powf(base, exph);
}

template <ggml_type type>
struct ggml_cuda_type_traits;

template<>
struct ggml_cuda_type_traits<GGML_TYPE_F16> {
    static constexpr int qk = 1;
    static constexpr int qr = 1;
    static constexpr int bs = sizeof(ggml_half);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q1_0> {
    static constexpr int qk = QK1_0;
    static constexpr int qr = QR1_0;
    static constexpr int qi = QI1_0;
    static constexpr int bs = sizeof(block_q1_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_0> {
    static constexpr int qk = QK2_0;
    static constexpr int qr = QR2_0;
    static constexpr int qi = QI2_0;
    static constexpr int bs = sizeof(block_q2_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_PQ2_0> {
    static constexpr int qk = QK_PQ2_0;
    static constexpr int qr = QR_PQ2_0;
    static constexpr int qi = QI_PQ2_0;
    static constexpr int bs = sizeof(block_pq2_0);
};

// PTQ1_0 packs trits base-3, five per byte, so element order is not positional. It
// follows the CPU codec exactly: a 16-byte chunk of qs, then an 8-byte chunk, then qh
// at four trits per byte. Trits come out by the base-3 remainder recurrence
// t = (v*3)>>8 with v = (v*3)&0xFF, two integer ops per step and no table.
static __device__ __forceinline__ int ptq1_0_trit(const block_ptq1_0 * x, const int e) {
    uint8_t b;
    int n;
    if (e < 80) {                       // qs[0..15], chunk of 16
        b = x->qs[e & 15];              n = e >> 4;
    } else if (e < 120) {               // qs[16..23], chunk of 8
        const int t = e - 80;
        b = x->qs[16 + (t & 7)];        n = t >> 3;
    } else {                            // qh[0..1], four trits per byte
        const int t = e - 120;
        b = x->qh[t & 1];               n = t >> 1;
    }

    uint32_t v = b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < n) {
            v = (v * 3) & 0xFF;
        }
    }
    return (int) ((v * 3) >> 8) - 1;
}

template<>
struct ggml_cuda_type_traits<GGML_TYPE_PTQ1_0> {
    static constexpr int qk = QK_PTQ1_0;
    static constexpr int qr = QR_PTQ1_0;
    static constexpr int qi = QI_PTQ1_0;
    static constexpr int bs = sizeof(block_ptq1_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_0> {
    static constexpr int qk = QK4_0;
    static constexpr int qr = QR4_0;
    static constexpr int qi = QI4_0;
    static constexpr int bs = sizeof(block_q4_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_1> {
    static constexpr int qk = QK4_1;
    static constexpr int qr = QR4_1;
    static constexpr int qi = QI4_1;
    static constexpr int bs = sizeof(block_q4_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_0> {
    static constexpr int qk = QK5_0;
    static constexpr int qr = QR5_0;
    static constexpr int qi = QI5_0;
    static constexpr int bs = sizeof(block_q5_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_1> {
    static constexpr int qk = QK5_1;
    static constexpr int qr = QR5_1;
    static constexpr int qi = QI5_1;
    static constexpr int bs = sizeof(block_q5_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q8_0> {
    static constexpr int qk = QK8_0;
    static constexpr int qr = QR8_0;
    static constexpr int qi = QI8_0;
    static constexpr int bs = sizeof(block_q8_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_TQ4_1S> {
    static constexpr int qk = QK_TQ4_1S;
    static constexpr int qr = 1;              // QR_TQ4_1S
    static constexpr int qi = QK_TQ4_1S / 4;  // = QK/(4*QR): 8 int8-quads per block
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_MXFP4> {
    static constexpr int qk = QK_MXFP4;
    static constexpr int qr = QR_MXFP4;
    static constexpr int qi = QI_MXFP4;
    static constexpr int bs = sizeof(block_mxfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_NVFP4> {
    static constexpr int qk = QK_NVFP4;
    static constexpr int qr = QR_NVFP4;
    static constexpr int qi = QI_NVFP4;
    static constexpr int bs = sizeof(block_nvfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_K;
    static constexpr int qi = QI2_K;
    static constexpr int bs = sizeof(block_q2_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q3_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_K;
    static constexpr int qi = QI3_K;
    static constexpr int bs = sizeof(block_q3_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_K;
    static constexpr int qi = QI4_K;
    static constexpr int bs = sizeof(block_q4_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR5_K;
    static constexpr int qi = QI5_K;
    static constexpr int bs = sizeof(block_q5_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q6_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR6_K;
    static constexpr int qi = QI6_K;
    static constexpr int bs = sizeof(block_q6_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XXS;
    static constexpr int qi = QI2_XXS;
    static constexpr int bs = sizeof(block_iq2_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XS;
    static constexpr int qi = QI2_XS;
    static constexpr int bs = sizeof(block_iq2_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_S;
    static constexpr int qi = QI2_S;
    static constexpr int bs = sizeof(block_iq2_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_XXS;
    static constexpr int qi = QI3_XXS;
    static constexpr int bs = sizeof(block_iq3_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_S;
    static constexpr int qi = QI1_S;
    static constexpr int bs = sizeof(block_iq1_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_M> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_M;
    static constexpr int qi = QI1_M;
    static constexpr int bs = sizeof(block_iq1_m);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_NL> {
    static constexpr int qk = QK4_NL;
    static constexpr int qr = QR4_NL;
    static constexpr int qi = QI4_NL;
    static constexpr int bs = sizeof(block_iq4_nl);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_XS;
    static constexpr int qi = QI4_XS;
    static constexpr int bs = sizeof(block_iq4_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_S;
    static constexpr int qi = QI3_S;
    static constexpr int bs = sizeof(block_iq3_s);
};

//////////////////////

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    // peer access availability: peer_access[from][to] = true when
    // cudaDeviceEnablePeerAccess(from, to) succeeded at init time.
    // When false, cross-device copies must use host staging instead.
    bool peer_access[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {{}};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

void ggml_cuda_set_device(int device);
int ggml_cuda_get_device();
bool ggml_cuda_host_pin_contains(const void * ptr, size_t size);
// Host-to-device copy split at host registration boundaries (pinned and pageable parts copied separately).
cudaError_t ggml_cuda_memcpy_h2d_async(void * dst, const void * src, size_t bytes, cudaStream_t stream, bool * split = nullptr);
cudaError_t ggml_cuda_host_register(void * ptr, size_t size, unsigned int flags);
void ggml_cuda_host_unregister(void * ptr);
// unregister several pointers after a single drain of all devices (same per-pointer rules as ggml_cuda_host_unregister)
void ggml_cuda_host_unregister_batch(void * const * ptrs, size_t n);

// raw device allocation, honors GGML_CUDA_ENABLE_UNIFIED_MEMORY. free with cudaFree
cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device);

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// GGML_CUDA_GRAPH_LOG=1 (opt-in): one INFO line per CUDA graph capture and per LRU graph eviction (cap GGML_CUDA_GRAPH_MAX)
static inline bool ggml_cuda_graph_log_on() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_GRAPH_LOG");
        return s != nullptr && atoi(s) > 0;
    }();
    return on;
}

// fork: GGML_CUDA_DISABLE_GRAPHS is read by value. Unset, empty or "0" keeps graphs on; any other value turns them
// off. A set "0" used to turn graphs off too (presence check), so a card preset's "1" could not be undone with "=0".
static inline bool ggml_cuda_graphs_disabled_by_env() {
    const char * e = getenv("GGML_CUDA_DISABLE_GRAPHS");
    return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
}

#ifdef USE_CUDA_GRAPH
// [GRAPHSHARE] GGML_CUDA_GRAPH_SHARE=1: one executable held by every cached graph of one topology class (graph-share.h).
// loaded_id = the graph whose parameters the executable holds now (0 = unknown, the next launch updates it first).
struct ggml_cuda_graph_shared_exec {
    cudaGraphExec_t exec = nullptr;
    uint64_t loaded_id = 0;
    ~ggml_cuda_graph_shared_exec() {
        if (exec != nullptr) {
            CUDA_CHECK(cudaGraphExecDestroy(exec));
        }
    }
};
#endif

struct ggml_cuda_graph {
#ifdef USE_CUDA_GRAPH
    ~ggml_cuda_graph() {
        if (instance != nullptr && !share) { // [GRAPHSHARE] a shared executable is destroyed with its last holder
            CUDA_CHECK(cudaGraphExecDestroy(instance));
        }
        for (cudaGraphExec_t exec : chunk_tail) {
            CUDA_CHECK(cudaGraphExecDestroy(exec));
        }
        if (graph != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t instance = nullptr;
    // [GRAPHSHARE] with share set, instance == share->exec (not owned here); share_id is unique per cached graph
    std::shared_ptr<ggml_cuda_graph_shared_exec> share;
    uint64_t share_class = 0;
    uint64_t share_id = 0;
    // [GLCHUNK] GGML_CUDA_GRAPH_CHUNK: with cuts, graph / instance hold the first chunk and chunk_tail the executables of the
    // chunks after it, launched in order
    std::vector<cudaGraphExec_t> chunk_tail;
    int  chunk_state = 0;     // 0 not checked, 1 the last whole capture was one chain of nodes (cuts are safe), -1 it was not
    bool chunk_tried = false; // a capture ran after the chain check passed (the one-time re-capture in chunks is done)
    size_t num_nodes = 0;
    std::vector<cudaGraphNode_t> nodes;
    bool disable_due_to_gpu_arch = false;
    bool warmup_complete = false;
    uint64_t uid = 0;
    uint64_t moe_cache_generation = 0;
    uint64_t pool_leg_generation = 0; // legacy (non-VMM) pool frees seen when this graph was last looked up
    uint64_t lsa_j3_generation = 0; // GGML_CUDA_LSA_J3_GRAPHS: see ggml_cuda_lsa_j3_generation
    std::vector<int> chunk_cut_node; // GGML_CUDA_LSA_AHEAD_GRAPHS: first node of each tail chunk (empty unless the flag is on)
    int64_t last_used_time = 0;
    int stable_calls = 0; // warmup: calls in a row with no property change (GGML_CUDA_GRAPH_WARMUP)
    uint64_t row_sig = 0; // GGML_CUDA_GRAPH_SUPERSEDE: first/last node op + shape at warmup (0 = not set)
    bool recaptured_last = false; // [HOSTGAP08] the last call re-captured a warm graph at once (GGML_CUDA_GRAPH_FAST_RECAPTURE)
    struct node_properties {
        ggml_tensor node;
        void *   node_src_data_ptrs[GGML_MAX_SRC];
        int64_t  node_src_ne[GGML_MAX_SRC][GGML_MAX_DIMS];
        size_t   node_src_nb[GGML_MAX_SRC][GGML_MAX_DIMS];
        uint64_t kv_stream_generation;
        uint16_t mm_prov;
    };
    std::vector<node_properties> node_props;
    uint64_t seen_hash = 0; // node_props is empty until a shape comes a second time: a hash of the same values, see ggml_cuda_graph_update_required
    int mm_prov_checked_nodes = -1; // node count for mm_prov_watch (-1 = unset)
    std::vector<std::pair<int, uint16_t>> mm_prov_watch; // (node_idx, prov) for MUL_MAT / MUL_MAT_ID nodes
    uint64_t nvfp4p_generation = 0; // GGML_CUDA_NVFP4_PLANAR: layout change invalidation
    // [NANO-CLIMB Unit B] Effective provenance + event-plan watch (pending warmup vs committed capture)
    // and verified captured kernel counts.
    struct nano_hc_tail_watch_entry {
        int      node_idx;
        uint32_t state;
    };
    struct nano_hc_tail_identity {
        std::vector<nano_hc_tail_watch_entry> watch;
        int      n_nodes   = -1;
        uint64_t event_sig = 0;
        bool     valid     = false;

        void reset() {
            watch.clear();
            n_nodes   = -1;
            event_sig = 0;
            valid     = false;
        }
        bool operator==(const nano_hc_tail_identity & o) const {
            if (valid != o.valid || n_nodes != o.n_nodes || event_sig != o.event_sig ||
                    watch.size() != o.watch.size()) {
                return false;
            }
            for (size_t k = 0; k < watch.size(); ++k) {
                if (watch[k].node_idx != o.watch[k].node_idx || watch[k].state != o.watch[k].state) {
                    return false;
                }
            }
            return true;
        }
        bool operator!=(const nano_hc_tail_identity & o) const {
            return !(*this == o);
        }
    };
    nano_hc_tail_identity nano_hc_tail_seen;
    nano_hc_tail_identity nano_hc_tail_captured;
    int64_t nano_hc_write_add_captured  = 0;
    int64_t nano_dual_rms_norm_captured = 0;
    bool    nano_hc_tail_counts_valid   = false; // true iff graph kernel inspection succeeded across all chunks

    bool is_enabled() const {
        static const bool disable_cuda_graphs_due_to_env = ggml_cuda_graphs_disabled_by_env();
        return !(disable_due_to_gpu_arch || disable_cuda_graphs_due_to_env);
    }
#endif
};

struct ggml_cuda_concurrent_event {
    std::vector<cudaEvent_t> join_events;
    cudaEvent_t              fork_event = nullptr;

    int                                          n_streams = 0;
    std::unordered_map<const ggml_tensor *, int> stream_mapping;

    // Original order of nodes in this concurrent region (before interleaving)
    // Used to restore grouping for fusion within streams
    std::vector<const ggml_tensor *> original_order;

    const ggml_tensor * join_node;

    ggml_cuda_concurrent_event() = default;

    ggml_cuda_concurrent_event(const ggml_cuda_concurrent_event &) = delete;
    ggml_cuda_concurrent_event & operator=(const ggml_cuda_concurrent_event &) = delete;

    explicit ggml_cuda_concurrent_event(int n_streams) : n_streams(n_streams) {
        join_events.resize(n_streams);

        for (size_t i = 0; i < join_events.size(); ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&join_events[i], cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    }

    ggml_cuda_concurrent_event(ggml_cuda_concurrent_event && other) noexcept
    : join_events(std::move(other.join_events))
    , fork_event(other.fork_event)
    , n_streams(other.n_streams)
    , stream_mapping(std::move(other.stream_mapping))
    , original_order(std::move(other.original_order))
    , join_node(other.join_node) {
        other.fork_event = nullptr;
    }

    // 1. check if any branches write to overlapping memory ranges (except the join node)
    // 2. check whether all srcs are either within the branch or outside the nodes covered by ggml_cuda_concurrent_event
    // we assume all nodes have the same buffer
    bool is_valid() const {
        std::vector<std::vector<std::pair<int64_t, int64_t>>> write_ranges;
        write_ranges.resize(n_streams);

        // get join_node's memory range to exclude from overlap checking.
        // multiple nodes can use join_node's buffer; we synchronize on the join node.
        const ggml_tensor * join_t     = join_node->view_src ? join_node->view_src : join_node;
        const int64_t       join_start = (int64_t) join_t->data;
        const int64_t       join_end   = join_start + ggml_nbytes(join_t);

        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer.
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // concurrent streams begin from 1
            write_ranges[stream - 1].emplace_back(t_start, t_end);
        }

        for (int i = 0; i < n_streams; ++i) {
            // sorts first by start then by end of write range
            std::sort(write_ranges[i].begin(), write_ranges[i].end());
        }

        bool writes_overlap = false;
        bool dependent_srcs = false;
        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // check if this buffer's write data overlaps with another stream's
            std::pair<int64_t, int64_t> data_range = std::make_pair(t_start, t_end);
            for (int i = 0; i < n_streams; ++i) {
                if (i == stream - 1) {
                    continue;
                }
                auto it = std::lower_bound(write_ranges[i].begin(), write_ranges[i].end(), data_range);

                if (it != write_ranges[i].end()) {
                    const std::pair<int64_t, int64_t> & other = *it;

                    // std::lower_bound returns the first element where other >= data_range (lexicographically).
                    // This guarantees other.first >= data_range.first.
                    // Therefore, overlap occurs iff other.first < data_range.second
                    // (i.e., the other range starts before this range ends).
                    if (other.first < data_range.second) {
                        GGML_LOG_DEBUG("Writes overlap for %s", tensor->name);
                        writes_overlap = true;
                        break;
                    }
                }
            }

            //check if all srcs are either in branch or don't have a branch
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (!tensor->src[i]) {
                    continue;
                }

                auto it = stream_mapping.find(tensor->src[i]);

                if (it == stream_mapping.end()) {
                    continue;
                }

                if (it->second != stream) {
                    dependent_srcs = true;
                    break;
                }
            }

            if (dependent_srcs || writes_overlap) {
                break;
            }
        }

        return !writes_overlap && !dependent_srcs;
    }

    ~ggml_cuda_concurrent_event() {
        if (fork_event != nullptr) {
            CUDA_CHECK(cudaEventDestroy(fork_event));
        }
        for (cudaEvent_t e : join_events) {
            if (e != nullptr) {
                CUDA_CHECK(cudaEventDestroy(e));
            }
        }
    }
};

struct ggml_cuda_stream_context {
    std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> concurrent_events;

    void reset() {
        concurrent_events.clear();
    }
};

// [#110 SF fold 2] GGML_VL_SF_CONVRING: ssm_conv reads its conv input straight from the two CONCAT operands
// (kept conv-state columns and the new rows) and writes the conv-state snapshot windows itself, so the CONCAT
// and the window CPY / CONT+SET_ROWS nodes are not launched (ggml_cuda_conv_ring_plan, ggml-cuda.cu).
#define GGML_CUDA_CONV_RING_MAX_T   8  // widest ubatch (tokens per sequence) the fused kernel takes
#define GGML_CUDA_CONV_RING_MAX_WIN 8  // snapshot windows per ssm_conv

// [CONVSPAN] LLAMA_INKLING2_CONV_SPAN=1 (default off): single-plane wide conv-state span layout.
// Read dynamically so in-process tests can toggle the flag; hot flag-off paths guard on shape or has_span first.
static inline bool ggml_cuda_conv_span_enabled() {
    const char * e = getenv("LLAMA_INKLING2_CONV_SPAN");
    return e != nullptr && *e != '\0' && atoi(e) != 0;
}

struct ggml_cuda_conv_ring_window {
    float *         dst        = nullptr; // static copy: sequence 0's row; ring: row 0 of the cache matrix
    const int32_t * rows       = nullptr; // ring: cache row of each sequence (set_rows indices); nullptr: static
    int64_t         row_stride = 0;       // floats: static, between sequences; ring, between cache rows
    int             s_idx      = 0;       // first conv-input column of the window
    int             n_cols     = 3;       // floats written per channel (d_conv - 1 for legacy; span_cols for conv_span)
    int64_t         ch_stride  = 3;       // floats between channels in dst (d_conv - 1 for legacy; span_w for conv_span)
};

struct ggml_cuda_conv_ring_args {
    const float * state    = nullptr;     // CONCAT src0: kept columns [d_conv - 1, channels, n_seqs], nb0 == 4
    int64_t       state_nb1 = 0;          // bytes
    int64_t       state_nb2 = 0;
    const float * x        = nullptr;     // CONCAT src1: new rows [n_t, channels, n_seqs], any strides
    int64_t       x_nb0    = 0;           // bytes
    int64_t       x_nb1    = 0;
    int64_t       x_nb2    = 0;
    int           n_win    = 0;
    bool          has_span = false;       // true only when LLAMA_INKLING2_CONV_SPAN is on and a window uses the 3D span layout
    ggml_cuda_conv_ring_window win[GGML_CUDA_CONV_RING_MAX_WIN]; // in graph order: a later window wins a shared address
};

struct ggml_backend_cuda_context {
    // fork: routed test controls and host launches belong to one backend, including during capture.
    int nano_mmid2_force = 0;
    uint64_t nano_mmid2_fires[8] = {};

    int device;
    std::atomic<int> nano_tail_test_fault{0};
    ggml_backend_dev_t backend_dev = nullptr; // cached device handle (avoids registry mutex in hot fusion matchers)
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = { { nullptr } };
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {nullptr};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {nullptr};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {0};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif
    bool scratch_borrowed = false;
    void * borrowed_blas_workspace = nullptr;

    // fork (Q4ARCH-G4): shared cuBLAS/cuBLASLt handle + workspace for a serialized peer context on the same device
    struct shared_blas_t {
        int device = -1;
        cublasHandle_t handle = nullptr;
        void * workspace = nullptr;
        size_t workspace_size = 0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        cublasLtHandle_t lt_handle = nullptr;
#endif
        // host-thread mutex and cross-stream completion event so two contexts can never overlap cuBLAS/workspace use
        std::mutex mtx;
        cudaEvent_t last_done = nullptr;
        uint64_t last_ctx_id = 0;
        ~shared_blas_t() {
            if (device < 0) { return; }
            ggml_cuda_set_device(device);
            if (last_done != nullptr) { CUDA_CHECK(cudaEventDestroy(last_done)); }
            if (handle != nullptr) { CUBLAS_CHECK(cublasDestroy(handle)); }
            if (workspace != nullptr) { CUDA_CHECK(cudaFree(workspace)); }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
            if (lt_handle != nullptr) { CUBLAS_CHECK(cublasLtDestroy(lt_handle)); }
#endif
        }
    };
    static uint64_t next_ctx_id() {
        static std::atomic<uint64_t> seq{1};
        return seq.fetch_add(1, std::memory_order_relaxed);
    }
    const uint64_t ctx_id = next_ctx_id();
    std::shared_ptr<shared_blas_t> shared_blas[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    int curr_stream_no = 0;

    // Per-graph-eval shared-quantize cache for the mmvq path. Several matvecs in one decode
    // layer consume the same normed activation (Q/V/K read attn_norm; the router, fused
    // gate/up and shared-expert gate read attn_post_norm), and each used to re-quantize it to
    // q8_1 — ~60% of all quantize launches were duplicates. The two most recent quantizations
    // are kept in persistent device buffers and reused when the same src1 tensor is seen again in
    // the same graph eval with identical layout. Stream ordering makes overwrite safe (all
    // consumers of the previous entry are already enqueued before the next quantize runs),
    // and the buffer only grows on shape changes, which force a CUDA-graph re-capture anyway.
    // Retired (outgrown) device buffers, freed at teardown. Named at class scope: MSVC mangles
    // a type nested in an unnamed struct as <unnamed-tag>, so two identical nested copies
    // collide into one decorated name and the linker rejects the object (LNK1179).
    struct retired_buf { char * ptr; size_t cap; int dev; };

    // fork: mask classes shared by attention layers on the main stream of one graph evaluation.
    struct {
        char * ptr = nullptr;
        size_t cap = 0;
        int dev = -1;
        const ggml_tensor * mask = nullptr;
        const void * data = nullptr;
        uint64_t epoch = 0;
        ggml_type type = GGML_TYPE_F16;
        int64_t stride = 0;
        int n_q = 0;
        int n_qtiles = 0;
        int n_ktiles = 0;
    } i8qk_flags;
    std::vector<retired_buf> i8qk_flags_retired; // outgrown i8qk_flags buffers, freed in release_scratch
    const ggml_cgraph * i8qk_mask_graph = nullptr;

    // Two entries: a layer can quantize one activation in both layouts (IQ4_XS swizzled and plain)
    // and read the first layout again after the second one.
    struct q8_cache_entry {
        char *              ptr  = nullptr;      // raw device memory (not pool), grow-only
        size_t              cap  = 0;            // usable bytes
        int                 dev  = -1;           // device the buffer was allocated on
        const ggml_tensor * src1 = nullptr;      // key: tensor identity ...
        const void *        data = nullptr;      // ... and its data pointer
        uint64_t            epoch = 0;           // valid only within this graph eval
        size_t              size = 0;            // quantized bytes
        int64_t             ne10_padded = 0;     // layout keys
        bool                swizzle_iq4 = false;
        uint64_t            last_use = 0;        // LRU order
    };

    struct {
        q8_cache_entry entries[3];
        int            n    = 2;                 // entries in use, 3 once one launch writes two rows for later (amp-norm-outs.cu)
        uint64_t       tick = 0;
        std::vector<retired_buf> retired;        // outgrown buffers, freed at teardown (captured graphs may still use them)
    } q8_cache;

    // fork: one-shot MMQ activation handoff from a producer to its next graph node.
    struct {
        char *              ptr = nullptr;
        size_t              cap = 0;
        int                 dev = -1;
        const ggml_tensor * src1 = nullptr;
        const ggml_tensor * consumer = nullptr;
        const void *        data = nullptr;
        uint64_t            epoch = 0;
        int64_t             ne[GGML_MAX_DIMS] = {};
        size_t              nb[GGML_MAX_DIMS] = {};
        int64_t             ne10_padded = 0;
        int                 layout = 0;
        cudaStream_t        stream = nullptr;
        std::vector<retired_buf> retired;
    } mmq_prefill_cache;

    // [INKSITUQ] one-shot handoff: the Inkling SITU kernel also writes the H128 int8 activation (q, then the fp32 scales)
    // of its MUL_MAT_ID consumer, which then skips its own quantize launch. Persistent memory (a captured graph replays
    // kernels that point at it), grow-only, retired buffers freed at teardown; main stream only (see inksituq.cu).
    struct {
        char *              ptr = nullptr;
        size_t              cap = 0;
        int                 dev = -1;
        const ggml_tensor * src1 = nullptr;
        const ggml_tensor * consumer = nullptr;
        const void *        data = nullptr;
        uint64_t            epoch = 0;
        int64_t             rows = 0;
        int                 K = 0;
        cudaStream_t        stream = nullptr;
        std::vector<retired_buf> retired;
    } ink_situq;

    // Same idea for the TQ activation pre-rotation (forward block WHT + q8_1 quantize): the MoE
    // gate and up projections consume the same normed activation, so the rotation ran twice per
    // layer. Keyed by tensor identity, data pointer, size and graph-eval epoch; main-stream only.
    struct {
        char *              ptr  = nullptr;
        size_t              cap  = 0;
        int                 dev  = -1;
        const ggml_tensor * src1 = nullptr;
        const void *        data = nullptr;
        uint64_t            epoch = 0;
        size_t              size = 0;
        std::vector<retired_buf> retired;        // outgrown buffers, freed at teardown (captured graphs may still use them)
    } tq_rot_cache;

    // [KAIFUSE R1] AI+ activation prep (Hadamard rotate + int8 quantize, ai4_quantize_x) shared by the AI+ matmuls
    // that read one activation: GDN qkv + z, attention q/k/v, FFN gate + up. Same keys and discipline as q8_cache
    // (tensor identity, data pointer, graph-eval epoch, main stream only, raw buffers freed at teardown), plus the prep
    // layout. A hit runs no kernel; the cached bytes are the ones the skipped launch would write. Assumes an AI+ matmul
    // input is not rewritten in place between its first and last AI+ consumer within one graph eval (true of every
    // model graph today: matmul inputs are norm / activation outputs, never state buffers). LLAMA_KAIFUSE=0 turns the
    // cache off for every AI+ consumer, the R2 draft shortlist path included.
    struct ai_prep_entry {
        char *              ptr     = nullptr;
        size_t              cap     = 0;
        int                 dev     = -1;
        const ggml_tensor * src1    = nullptr;
        const void *        data    = nullptr;
        uint64_t            epoch   = 0;
        int64_t             n_rows  = 0;
        int64_t             k       = 0;
        int                 layout  = 0;     // ai4 prep layout: xsh | variant << 1
        uint64_t            last_use = 0;
    };
    struct {
        ai_prep_entry            entries[3];  // AI4_PREP_CACHE_BYTES each (ai4.cu); only an [OPT9] fused entry grows one
        std::vector<retired_buf> retired;     // [OPT9] buffers a grown entry replaced: a captured graph may still read them
        uint64_t                 tick = 0;
    } ai_prep_cache;

    // [PREFILL-GLUE] opt-in (default off) quantized activations written by a fused GLU / RMS_NORM producer next to its
    // f32 output (prefill-glue.cu). A consumer matmul takes one only on an exact match (tensor, data, shape, layout, epoch).
    enum prefill_act_kind {
        PREFILL_ACT_NONE    = 0,
        PREFILL_ACT_AI4     = 1,
        PREFILL_ACT_NVFP4PF = 2,
        PREFILL_ACT_MMQ     = 3,
    };
    struct prefill_act_entry {
        char *              ptr          = nullptr;
        size_t              cap          = 0;
        int                 dev          = -1;
        const ggml_tensor * src1         = nullptr;
        const void *        data         = nullptr;
        uint64_t            epoch        = 0;
        int64_t             n_rows       = 0;
        int64_t             k            = 0;
        int64_t             k_padded     = 0;
        int                 kind         = PREFILL_ACT_NONE;
        int                 param        = 0;
        size_t              aux_off      = 0;
        int                 rem_uses     = 0;
        uint64_t            born         = 0;
        uint64_t            last_use     = 0;
        std::vector<retired_buf> retired;
    };
    struct {
        prefill_act_entry entries[8];
        uint64_t          tick = 0;
    } prefill_act_cache;

    // Per-expert address tables for the MoE weight indirection (see tq_build_expert_table). One
    // entry per expert tensor, built on first use and kept for the life of the context: a captured
    // graph replays kernels that read this exact address, so it cannot be pool memory and cannot be
    // freed early. Same discipline as the caches above.
    struct moe_expert_table {
        const void *  base      = nullptr;   // src0->data the table was built from
        int64_t       nb_expert = 0;
        int           n_expert  = 0;
        int           dev       = -1;
        const void ** ptr       = nullptr;   // device array of n_expert addresses
    };
    std::vector<moe_expert_table> moe_tables;
    std::vector<retired_buf>      moe_tables_retired;

    // The cached table for this expert tensor, built on first use. Stable across calls so a
    // captured graph can keep referencing it.
    const void ** moe_expert_table_get(const ggml_tensor * src0, int64_t nb_expert, cudaStream_t stream);

    std::vector<ggml_cuda_autofuse_plan> autofuse_plans;

    uint64_t graph_epoch = 1;

    // Fusion hit counters. Read through ggml_backend_cuda_fusion_count(); test-backend-ops uses
    // them to check that a fusion actually fired, not only that the fused result is right.
    struct {
        int64_t autofuse      = 0;
        int64_t elem_chain    = 0;   // elementwise chains launched (ggml_cuda_fuse_elem_chain)
        int64_t q8_cache_hits = 0;   // mmvq shared-quantize cache hits
        int64_t mmq_prefill = 0;
        int64_t mmq_prefill_q8 = 0;
        int64_t mmq_prefill_q8_hits = 0;
        int64_t fused_add     = 0;   // tuned multi-ADD runs (ggml_cuda_op_fused_add)
        int64_t fused_mul     = 0;   // tuned multi-MUL runs (ggml_cuda_op_fused_mul)
        int64_t mul_mat_bias  = 0;   // ADD epilogues folded into mul_mat_vec (bias or a full
                                     // same-shape residual: both arrive as fusion x_bias)
        int64_t mul_mat_glu   = 0;   // GLU epilogues folded into mul_mat_vec
        int64_t mmq_pair      = 0;   // prompt products reusing one activation/route preparation
        int64_t sj_compact    = 0;   // SJ compact-gather attention dispatches
        int64_t sj_mask_kq    = 0;   // SJ masked-KQ enabled kernel dispatches
        int64_t mmf_split     = 0;   // narrow MMF split-warp dispatches
        int64_t norm_pair_concat = 0; // RMS_NORM+MUL pairs written straight into a CONCAT (ggml_cuda_fuse_norm_pair_concat)
        int64_t moe_og_async = 0;
        int64_t moe_og_join = 0;
        int64_t moe_og_fallback = 0;
        int64_t gdn_cache_store = 0; // GDN launches replacing a snapshot copy or scatter
        int64_t gdn_state_read = 0;  // gated_delta_net launches that read the state through s_copy (#87)
        int64_t add_rms       = 0;   // fused ADD + RMS_NORM + MUL runs (ggml_cuda_op_add_rms_norm_mul) [#46]
        int64_t add_rms_q8    = 0;   // ... of which also prefilled the q8_1 cache for the next MMVQ consumer
        int64_t ai_prep_runs  = 0;   // AI+ activation preps launched (cached or not) [KAIFUSE R1]
        int64_t ai_prep_hits  = 0;   // ... AI+ matmuls that reused a cached prep instead
        int64_t ai_fuse_norm_q       = 0;   // [OPT9] RMS_NORM+MUL that also wrote the AI+ consumer's int8 activation
        int64_t ai_fuse_glu_q        = 0;   // [OPT9] GLU that also wrote the AI+ consumer's int8 activation
        int64_t ai_fuse_dense_glu    = 0;   // [OPT9] dense AI+ gate + up + GLU launches
        int64_t ai_fuse_dense_glu_q8 = 0;   // [OPT9] ... that also wrote the down product's int8 activation
        int64_t ai_mmv_group_spec    = 0;   // [OPT9] grouped AI+ mmv launches at 9..32 tokens
        int64_t cuda_graph_replays = 0;   // CUDA graph launches that replayed without a re-capture [KAIFUSE test]
        int64_t top_k_mr = 0;             // fork: TOP_K nodes captured with one radix sort per row
        int64_t cuda_graph_captures = 0;  // CUDA graph captures completed by this context
        int64_t cuda_graph_chunked_captures = 0; // CUDA graph captures that split into >= 2 chunks by this context
        int64_t exl3_ffn_bridge = 0; // EXL3 gate/up -> SwiGLU -> down runs through ggml_cuda_exl3_ffn_bridge [#74]
        int64_t exl3_fold_norm = 0;  // RMS_NORM+MUL that also wrote the EXL3 consumer's glued input [#136]
        int64_t exl3_fold_add  = 0;  // EXL3 glue_outs that added the residual ADD [#136]
        int64_t exl3_fold_gu   = 0;  // fused [gate | up] EXL3 FFNs through the bridge [#136]
        int64_t conv_ring     = 0;   // ssm_conv launches that read the CONCAT operands and wrote the windows [#110]
        int64_t nemotron_ssm  = 0;
        int64_t nemotron_moe  = 0;
        int64_t moe_bank_mixed = 0;
        int64_t moe_bank_routing = 0;
        int64_t router_f32 = 0;
        int64_t topk_redux = 0;
        int64_t moe_reduce_par = 0;
        int64_t moe_bank_pair = 0;
        int64_t moe_bank_pair_glu = 0;
        int64_t moe_bank_mixed_reduce = 0;
        int64_t moe_bank_down_reduce = 0;   // routed sums written by the banked down launch
        int64_t mmq_route_skip = 0;         // prompt MUL_MAT_IDs that left out the hot-bank routes
        int64_t moe_onechain_fill = 0;      // AI+ bank products written into the regular prompt expert output
        int64_t prefill_glu_actq = 0;       // [PREFILL-GLUE] fused SITU / GLU runs that also wrote a quantized activation
        int64_t prefill_norm_actq = 0;      // [PREFILL-GLUE] fused RMS_NORM(+ADD) runs that also wrote one
        int64_t prefill_mix_actq = 0;       // [PREFILL-GLUE] depth mix + norm runs that also wrote one
        int64_t prefill_actq_hits = 0;      // [PREFILL-GLUE] consumer matmuls that took a cached activation
        int64_t m5_ai8h_vgroup = 0;         // [M5-RES] AI8H verify groups (shared activation quantize) launched by this context
        int64_t verify_q8a16         = 0;
        int64_t verify_q8tc          = 0;
        int64_t verify_q8tc_sk       = 0;
        int64_t verify_q8tc_w32      = 0;
        int64_t verify_mu_groups     = 0;
        int64_t verify_mmq           = 0;
        int64_t verify_mmvq          = 0;
        int64_t verify_amp           = 0;   // products taken by amp-mt, amp-mq8 or the few-row tile kernel, which stand in front of the routes above
        int64_t nano_q8mv_single     = 0;   // [NANO-Q8MV] single-matrix batch-1 Q8_0 x F32 mat-vec launches
        int64_t nano_q8mv_group      = 0;   // [NANO-Q8MV] grouped sibling Q8_0 mat-vec launches
        int64_t nano_q8mv_concat3    = 0;   // [NANO-Q8MV] fused 3-way Q/K/V + concat launches
        int64_t nano_q8mv_cta_sk     = 0;   // [NANO-Q8MV] intra-CTA multi-warp split-K launches
        int64_t nano_q8mv_splitk     = 0;   // [NANO-Q8MV] opt-in 2-pass cross-CTA split-K launches
        int64_t nano_q8mv_persistent = 0;   // [NANO-Q8MV] persistent tall-matrix launches
        int64_t nano_q8mv_normq      = 0;   // [NANO-Q8MV] NORMQ-fused batch-1 Q8_0 mat-vec launches
        int64_t ink_mmgroup          = 0;   // [INKGLUE] grouped Q8_0 decode mat-vec launches
        int64_t ink_normq            = 0;   // [INKGLUE] fused RMS_NORM+MUL + grouped Q8_0 launches
        int64_t shared_expert_glu    = 0;   // fused routed + shared-expert MMVQ+GLU launches
        int64_t nano_hc_write_add  = 0;     // [NANO-CLIMB Unit B] eager/capture dispatches of nano_hc_write_add_f32 by this context
        int64_t nano_dual_rms_norm = 0;     // [NANO-CLIMB Unit B] eager/capture dispatches of nano_dual_rms_norm_mul_f32 by this context
        int64_t nano_hc_write_add_capture  = 0; // [NANO-CLIMB Unit B] nano_hc_write_add_f32 kernel nodes verified in captured CUDA graphs
        int64_t nano_dual_rms_norm_capture = 0; // [NANO-CLIMB Unit B] nano_dual_rms_norm_mul_f32 kernel nodes verified in captured CUDA graphs
        int64_t nano_hc_write_add_replay   = 0; // [NANO-CLIMB Unit B] replayed launches of captured nano_hc_write_add_f32 kernels
        int64_t nano_dual_rms_norm_replay  = 0; // [NANO-CLIMB Unit B] replayed launches of captured nano_dual_rms_norm_mul_f32 kernels
        int64_t nano_hc_tail_capture_invalid = 0; // [NANO-CLIMB Unit B] captures where graph kernel inspection failed (counts unknown)
        int64_t nano_hc_tail_replay_invalid  = 0; // [NANO-CLIMB Unit B] replays of a captured graph whose kernel counts are unknown
        int64_t concurrent_event_joins     = 0;
        int64_t concurrent_event_forks     = 0; // [NANO-CLIMB Unit B] concurrent-stream fork launches executed by this context
        int64_t cuda_graph_share_attaches = 0;
        int64_t cuda_graph_capture_failures = 0;
        int64_t hc_fuse_wmrn   = 0;         // [NANO-HC-FUSE] fused write_add + next_mix + read + rms_norm + mul
        int64_t hc_fuse_wrn    = 0;         // [NANO-HC-FUSE] fused write_add + read + rms_norm + mul
        int64_t hc_fuse_rn     = 0;         // [NANO-HC-FUSE] fused read + rms_norm + mul
        int64_t hc_fuse_wa     = 0;         // [NANO-HC-FUSE] fused write_add
        int64_t hc_fuse_mix    = 0;         // [NANO-HC-FUSE] standalone 3x3 HC stream mix
        int64_t topk_hist_direct = 0;       // [TOPK_HIST_DIRECT] multi-CTA 12-bit histogram Top-K dispatches
        int64_t topk_hist_direct_sparse = 0; // [TOPK_HIST_DIRECT] direct sparse-index list builds (bypassing mask scan)
        int64_t topk_hist_direct_mask_elide = 0; // [TOPK_HIST_DIRECT] TOP_K_MASK nodes elided on ncols1==1 sparse FA
    } fusion_stats;
    // Landing slots for paged-in experts. One slab per expert tensor, n_slots experts wide; the
    // address table is pointed at a slot instead of at the expert's home address once it is copied.
    struct moe_expert_slab {
        const void * base = nullptr;
        int64_t      nb_expert = 0;
        int          n_slots = 0;
        int          n_expert = 0;
        int          n_routed = 0;
        int          dev = -1;
        void *       slab = nullptr;
        // residency bookkeeping, all device-resident so the policy stays inside the graph
        int32_t *    slot_expert = nullptr;   // n_slots,  expert in this slot or -1
        int32_t *    claim       = nullptr;   // n_slots,  lowest routed index claiming it this call
        int32_t *    hit         = nullptr;   // n_routed, already resident
        int32_t *    won         = nullptr;   // n_routed, will read from a slot rather than in place
        int32_t *    miss_expert = nullptr;   // n_routed
        int32_t *    miss_slot   = nullptr;   // n_routed
        int32_t *    n_miss      = nullptr;   // 1
    };
    std::vector<moe_expert_slab> moe_slabs;

    moe_expert_slab * moe_expert_slab_get(const ggml_tensor * src0, int64_t nb_expert,
                                          int n_expert, int n_routed, cudaStream_t stream);

    // [#87] gated_delta_net nodes of the graph being evaluated whose GET_ROWS state gather is skipped:
    // the launch reads sequence s's input state from base + rows[s] * row_stride instead of src[5].
    // Filled by ggml_cuda_gdn_state_read_plan at the start of each evaluation, cleared at its end.
    struct topk_hist_direct_fa_entry {
        const ggml_tensor * fa         = nullptr;
        const ggml_tensor * orig_mask  = nullptr;
        const ggml_tensor * top_k      = nullptr;
        bool                elide_mask = false;
        mutable bool        mask_consumed = false; // set when launch_fattn swapped in orig_mask (sparse ncols1 == 1)
    };
    std::vector<topk_hist_direct_fa_entry> topk_hist_direct_fas;

    struct gdn_state_read_entry {
        const ggml_tensor * gdn        = nullptr;
        const float *       base       = nullptr;
        const int32_t *     rows       = nullptr;
        int64_t             row_stride = 0;       // floats
        bool                used       = false;
    };
    std::vector<gdn_state_read_entry> gdn_state_reads;

    // [GDNDIRECT] prefixed (folded replay) gated_delta_net nodes whose final-state / checkpoint block cpy into
    // the recurrent cache is skipped: the launch stores those blocks at final_dst / ckpt_dst (one sequence,
    // D-float rows). Filled by ggml_cuda_gdn_replay_direct_plan, checked and cleared at the end of each evaluation.
    struct gdn_replay_direct_entry {
        const ggml_tensor * gdn       = nullptr;
        float *             final_dst = nullptr;
        float *             ckpt_dst  = nullptr; // nullptr: the checkpoint block stays in the op output
        float *             ingr_dst  = nullptr; // the K new ingredient slots (ring row); nullptr: op output
        bool                used      = false;
    };
    std::vector<gdn_replay_direct_entry> gdn_replay_directs;

    // [ROUNDFIX] lightning_indexer nodes whose pooled-key GET_ROWS gather is skipped (GGML_CUDA_LID_GATHER=1):
    // the vec/rows launch reads key i from base + rows[i] * row_stride (F16 or Q8_0 rows) instead of src[1].
    // Filled by ggml_cuda_lid_gather_plan at the start of each evaluation, cleared at its end.
    struct lid_gather_entry {
        const ggml_tensor * lid        = nullptr;
        const char *        base       = nullptr;
        const int32_t *     rows       = nullptr;
        size_t              row_stride = 0; // bytes
        ggml_type           cache_type = GGML_TYPE_F16;
        bool                used       = false;
    };
    std::vector<lid_gather_entry> lid_gathers;

    // [#110 SF fold 2] ssm_conv nodes of the graph being evaluated that run the conv-ring kernel. Filled by
    // ggml_cuda_conv_ring_plan at the start of each evaluation, cleared at its end.
    struct conv_ring_entry {
        const ggml_tensor *      conv = nullptr;
        ggml_cuda_conv_ring_args args;
        bool                     used = false;
    };
    std::vector<conv_ring_entry> conv_rings;

#ifdef USE_CUDA_GRAPH
    std::unordered_map<uint64_t, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;
    // Guards the structure of cuda_graphs. The thread that computes on this backend may be the prompt pipeline's tail
    // worker while the main thread already runs graph_optimize for the next ubatch. Only the computing thread adds or
    // erases entries; graph_optimize looks up with cuda_graph_enabled_peek.
    std::mutex cuda_graphs_mu;
    // [GRAPHSHARE] topology class -> the executable its graphs share (GGML_CUDA_GRAPH_SHARE=1; empty when off)
    std::unordered_map<uint64_t, std::weak_ptr<ggml_cuda_graph_shared_exec>> graph_share;

    // Minimum CUDA graph cache size (raised automatically for multi-subgraph tensor-split runs).
    size_t graph_cache_min = 64;

    // GGML_CUDA_GRAPH_MAX=N (default 64): explicit env override; 0 means unset
    static size_t env_max_cuda_graphs() {
        static const size_t v = [] {
            const char * s = getenv("GGML_CUDA_GRAPH_MAX");
            const int n = s ? atoi(s) : 0;
            return (size_t) (n > 0 ? n : 0);
        }();
        return v;
    }

    // GGML_CUDA_GRAPH_MAX=N (default 64): most graphs kept; the least recently used is evicted (and logged) past it
    static size_t max_cuda_graphs() {
        const size_t env_v = env_max_cuda_graphs();
        return env_v > 0 ? env_v : 64;
    }

    // Effective per-context graph cap: explicit GGML_CUDA_GRAPH_MAX wins, else max(64, graph_cache_min).
    size_t effective_max_cuda_graphs() const {
        const size_t env_v = env_max_cuda_graphs();
        return env_v > 0 ? env_v : std::max<size_t>(64, graph_cache_min);
    }

    int64_t last_graph_eviction_sweep = 0;
    uint64_t n_lru_evictions = 0;

    // GGML_CUDA_GRAPH_SUPERSEDE=1 (opt-in, default off; ggml_cuda_graph_supersede_on in ggml-cuda.cu): called when
    // `keep` finishes warmup and is about to be captured. Every other cached graph that holds an executable, has the
    // same row signature (first/last node op + shape, node count left out) and has not been looked up for min_idle_us
    // is erased, which destroys its executable. A decode / verify graph whose node count grows with the fill gets a
    // new key and a new executable while the old one stays for GGML_CUDA_GRAPH_EVICT_S; on an 8 GB card each such step
    // is ~20 MiB of driver memory (after a checkpoint restore: +24..56 MiB over the fresh fit). Speed only: an erased
    // shape that comes back warms up and captures again.
    size_t supersede_cuda_graphs(const ggml_cuda_graph * keep, uint64_t row_sig, int64_t min_idle_us) {
        std::lock_guard<std::mutex> graphs_lock(cuda_graphs_mu);
        const int64_t time_now = ggml_time_us();
        size_t n = 0;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            const ggml_cuda_graph * g = it->second.get();
            if (g != keep && g->instance != nullptr && g->row_sig == row_sig &&
                    time_now - g->last_used_time >= min_idle_us) {
                it = cuda_graphs.erase(it);
                n++;
            } else {
                ++it;
            }
        }
        return n;
    }

    // whether a graph with this key would run as a CUDA graph; never adds, erases or refreshes an entry
    bool cuda_graph_enabled_peek(uint64_t graph_key) {
        std::lock_guard<std::mutex> graphs_lock(cuda_graphs_mu);
        const auto it = cuda_graphs.find(graph_key);
        static const bool enabled_by_env = !ggml_cuda_graphs_disabled_by_env();
        return it != cuda_graphs.end() ? it->second->is_enabled() : enabled_by_env;
    }

    ggml_cuda_graph * cuda_graph(uint64_t graph_key) {
        std::lock_guard<std::mutex> graphs_lock(cuda_graphs_mu);
        const int64_t time_now = ggml_time_us();

        // sweep every 5s, evicting cuda graphs unused for GGML_CUDA_GRAPH_EVICT_S seconds (default 300):
        // decode graphs must survive a long prompt and the gap between requests, or every request
        // pays capture + instantiate for each graph shape again
        static const int64_t evict_us = [] {
            const char * s = getenv("GGML_CUDA_GRAPH_EVICT_S");
            const int v = s ? atoi(s) : 300;
            return (int64_t) (v > 0 ? v : 300) * 1'000'000;
        }();
        if (time_now - last_graph_eviction_sweep >= 5'000'000) {
            last_graph_eviction_sweep = time_now;
            for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
                if (time_now - it->second->last_used_time >= evict_us) {
                    it = cuda_graphs.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto it = cuda_graphs.find(graph_key);
        if (it == cuda_graphs.end()) {
            const size_t cap = effective_max_cuda_graphs();
            while (cuda_graphs.size() >= cap) {
                auto lru = cuda_graphs.begin();
                for (auto c = cuda_graphs.begin(); c != cuda_graphs.end(); ++c) {
                    if (c->second->last_used_time < lru->second->last_used_time) {
                        lru = c;
                    }
                }
                // the cap must be >= the graphs one token uses on this device (splits x compute/optimize), else every
                // eval misses and no graph is ever used; the count in the log line (GGML_CUDA_GRAPH_LOG=1) shows that thrash
                ++n_lru_evictions;
                if (ggml_cuda_graph_log_on() && (n_lru_evictions <= 256 || n_lru_evictions % 1024 == 0)) {
                    GGML_LOG_INFO("cuda_graph: evict lru key %016llx (cap %zu, eviction %llu), unused %lld ms, instance %d\n",
                        (unsigned long long) lru->first, cap, (unsigned long long) n_lru_evictions,
                        (long long) ((time_now - lru->second->last_used_time) / 1000), (int) (lru->second->instance != nullptr));
                }
                cuda_graphs.erase(lru);
            }
            it = cuda_graphs.emplace(graph_key, std::make_unique<ggml_cuda_graph>()).first;
        }
        it->second->last_used_time = time_now;
        return it->second.get();
    }

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const {
        for (const auto & [key, graph] : cuda_graphs) {
            if (graph && graph->is_enabled()) {
                return true;
            }
        }
        return false;
    }

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const {
        for (const auto & [key, graph] : cuda_graphs) {
            if (graph && graph->instance != nullptr) {
                return true;
            }
        }
        return false;
    }
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device) :
        device(device),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ggml_cuda_stream_context concurrent_stream_context;
    std::unique_ptr<ggml_cuda_concurrent_event> moe_demand_events;

    ~ggml_backend_cuda_context();

    void release_scratch(bool preserve_blas = false);

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context &       stream_context()       { return concurrent_stream_context; }
    const ggml_cuda_stream_context & stream_context() const { return concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (auto & sb = shared_blas[device][curr_stream_no]) {
            GGML_ASSERT(!scratch_borrowed);
            CUBLAS_CHECK(cublasSetStream(sb->handle, stream()));
            return sb->handle;
        }
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            GGML_ASSERT(!scratch_borrowed);
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (auto & sb = shared_blas[device][curr_stream_no]) {
            if (sb->lt_handle == nullptr) {
                ggml_cuda_set_device(device);
                CUBLAS_CHECK(cublasLtCreate(&sb->lt_handle));
            }
            return sb->lt_handle;
        }
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }

    // fork: captured router launches on stream zero retain this address until context teardown.
    unsigned int * router_f32_done = nullptr;

    // Native safetensors EXL3 reductions can overlap across backend contexts and streams.
    int * exl3_int8_counter_storage[GGML_CUDA_MAX_STREAMS] = {};
    bool  exl3_int8_counter_init[GGML_CUDA_MAX_STREAMS]    = {};
};

char * ggml_cuda_mmq_prefill_q8_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
                                       const ggml_tensor * consumer, int64_t ne10_padded);

struct ggml_cuda_mm_fusion_args_host {
    const ggml_tensor * x_bias = nullptr;
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * gate_bias = nullptr;
    const ggml_tensor * x_scale = nullptr;
    const ggml_tensor * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    ggml_prec prec_src1 = GGML_PREC_UNDEFINED; // src1 precision requested by the fused MUL_MATs (MMQ)
    const ggml_tensor * shared_up = nullptr;
    const ggml_tensor * shared_gate = nullptr;
    ggml_tensor * shared_dst = nullptr;
};
struct ggml_cuda_mm_fusion_args_device {
    const void * x_bias = nullptr;
    const void * gate = nullptr;
    const void * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    const void * shared_up = nullptr;
    const void * shared_gate = nullptr;
    float * shared_dst = nullptr;
    uint32_t shared_stride_col_dst = 0;
};

struct ggml_cuda_kernel_launch_params {
    dim3 block_nums;
    dim3 block_dims;
    size_t shmem;
    cudaStream_t stream;

    // size_t shmem
    ggml_cuda_kernel_launch_params(const dim3& block_nums_, const dim3& block_dims_, const size_t shmem_, const cudaStream_t stream_)
        : block_nums(block_nums_), block_dims(block_dims_), shmem(shmem_), stream(stream_) {}

    // Some call sites pass ints instead of the required size_t. This 2nd constructor casts int->size_t to avoid these -Wnarrowing warnings.
    ggml_cuda_kernel_launch_params(const dim3& block_nums_, const dim3& block_dims_, const int shmem_, const cudaStream_t stream_)
        : block_nums(block_nums_), block_dims(block_dims_), shmem((size_t)shmem_), stream(stream_) {}
};

#if defined(GGML_CUDA_USE_PDL)
struct ggml_cuda_pdl_config {
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t  cfg;

    ggml_cuda_pdl_config(const ggml_cuda_kernel_launch_params & params) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;

        cfg = {};
        cfg.gridDim          = params.block_nums;
        cfg.blockDim         = params.block_dims;
        cfg.dynamicSmemBytes = params.shmem;
        cfg.stream           = params.stream;
        cfg.attrs            = &attr;
        cfg.numAttrs         = 1;
    }

    // Delete due to &attr
    ggml_cuda_pdl_config(const ggml_cuda_pdl_config&) = delete;
    ggml_cuda_pdl_config& operator=(const ggml_cuda_pdl_config&) = delete;
    ggml_cuda_pdl_config& operator=(ggml_cuda_pdl_config&&) = delete;

};

static bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}

#endif //defined(GGML_CUDA_USE_PDL)

// PDL and __restrict__ need to be mutually exclusive, see https://github.com/ggml-org/llama.cpp/pull/24030. Expands per pass (host pass has no __CUDA_ARCH__): use it on locals in a kernel body, never on a __global__ parameter (host stub and kernel signatures would differ on sm_90+, issue #145).
# if (defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER)
# define GGML_CUDA_RESTRICT
# else
# define GGML_CUDA_RESTRICT __restrict__
# endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER

template<typename Kernel, typename... Args>
static __inline__ void ggml_cuda_kernel_launch(Kernel kernel, const ggml_cuda_kernel_launch_params & launch_params, Args&&... args) {
#if defined(GGML_CUDA_USE_PDL)

    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();

    if (env_pdl_enabled && ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(kernel))) {
        auto pdl_cfg = ggml_cuda_pdl_config(launch_params);

        CUDA_CHECK(cudaLaunchKernelEx(&pdl_cfg.cfg, kernel, std::forward<Args>(args)... ));
        return;
    }
#endif //defined(GGML_CUDA_USE_PDL)

    kernel<<<launch_params.block_nums, launch_params.block_dims, launch_params.shmem, launch_params.stream>>>(std::forward<Args>(args)... );
    CUDA_CHECK(cudaGetLastError());
}
