#pragma once

#include <cstddef>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif

// Graph-capture-safe one-time upload to a __device__ / __constant__ symbol.
// Temporarily switches the calling thread's stream capture mode to Relaxed and performs
// the H2D copy on a dedicated cudaStreamNonBlocking side stream, then synchronizes that
// side stream so the symbol is populated before any captured or subsequent kernel reads it,
// without failing or injecting nodes into an active CUDA graph capture.
template <typename T>
static inline cudaError_t ggml_cuda_capture_safe_memcpy_to_symbol(
        const T & symbol,
        const void * src,
        const size_t count,
        const size_t offset = 0) {
    if (count == 0) {
        return cudaSuccess;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 10010)
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaError_t err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (err != cudaSuccess) {
        return err;
    }

    struct capture_mode_restore {
        cudaStreamCaptureMode saved;
        ~capture_mode_restore() {
            cudaStreamCaptureMode cur = saved;
            (void) cudaThreadExchangeStreamCaptureMode(&cur);
        }
    } restore_guard{mode};

    cudaStream_t side_stream = nullptr;
    err = cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        return err;
    }

    err = cudaMemcpyToSymbolAsync(symbol, src, count, offset, cudaMemcpyHostToDevice, side_stream);
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(side_stream);
    }

    const cudaError_t destroy_err = cudaStreamDestroy(side_stream);
    return err != cudaSuccess ? err : destroy_err;
#else
    return cudaMemcpyToSymbol(symbol, src, count, offset, cudaMemcpyHostToDevice);
#endif
}
