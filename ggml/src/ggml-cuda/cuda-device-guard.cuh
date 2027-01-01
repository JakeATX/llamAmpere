#pragma once

#include "common.cuh"

// Lightweight RAII guard that restores the calling thread's active CUDA/HIP/MUSA device on scope exit.
struct ggml_cuda_device_guard {
    int  prev_dev    = -1;
    bool best_effort = false;

    explicit ggml_cuda_device_guard(bool best_effort_ = false) : best_effort(best_effort_) {
        if (cudaGetDevice(&prev_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            prev_dev = -1;
        }
    }

    ~ggml_cuda_device_guard() {
        if (prev_dev < 0) {
            return;
        }
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        if (cur_dev != prev_dev) {
            const cudaError_t err = cudaSetDevice(prev_dev);
            if (err != cudaSuccess) {
                if (best_effort) {
                    (void) cudaGetLastError();
                } else {
                    CUDA_CHECK(err);
                }
            }
        }
    }

    ggml_cuda_device_guard(const ggml_cuda_device_guard &) = delete;
    ggml_cuda_device_guard & operator=(const ggml_cuda_device_guard &) = delete;
};
