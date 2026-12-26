#pragma once

#include <cctype>
#include <cstddef>
#include <cstring>

// Windows WDDM device-wide free VRAM clamp via dynamically loaded nvml.dll.
// On Windows WDDM, cudaMemGetInfo() reports per-process CUDA budget estimates and can
// miss 1-2+ GiB held by DWM, browsers, or other apps, allowing ElasticKV / KV-tier VMM
// growth or mmproj swaps to cross physical VRAM and trigger silent WDDM Shared GPU Memory
// paging. Clamping reported free VRAM to min(cuda_free, nvml_free) keeps all VRAM headroom
// checks grounded in true physical device-wide free VRAM.
// Kill switch: GGML_CUDA_WIN_NVML=0 (or false/off/no).

static inline bool ggml_cuda_win_nvml_enabled_from_env(const char * env_val) {
    if (env_val == nullptr || env_val[0] == '\0') {
        return true;
    }
    char buf[16];
    size_t n = 0;
    for (; env_val[n] != '\0' && n + 1 < sizeof(buf); ++n) {
        buf[n] = (char) std::tolower((unsigned char) env_val[n]);
    }
    buf[n] = '\0';
    return std::strcmp(buf, "0") != 0 &&
           std::strcmp(buf, "false") != 0 &&
           std::strcmp(buf, "off") != 0 &&
           std::strcmp(buf, "no") != 0;
}

static inline size_t ggml_cuda_win_vram_clamp_free(size_t cuda_free, size_t nvml_free) {
    return nvml_free < cuda_free ? nvml_free : cuda_free;
}

// Queries true device-wide physical free VRAM on Windows via nvml.dll (cached per physical device).
// Returns true and writes *nvml_free_out on success; returns false on non-Windows, HIP/MUSA,
// when GGML_CUDA_WIN_NVML=0, or if nvml.dll / the device handle is unavailable.
bool ggml_cuda_win_nvml_get_free(
        int physical_device,
        bool (*get_pci_fn)(int dev, char * buf, int len),
        size_t * nvml_free_out);

#if defined(__CUDACC__)
static inline void ggml_cuda_win_nvml_clamp_free(int physical_device, size_t * free_out) {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (free_out == nullptr) {
        return;
    }
    auto get_pci = [](int dev, char * buf, int len) -> bool {
        return cudaDeviceGetPCIBusId(buf, len, dev) == cudaSuccess;
    };
    size_t nvml_free = 0;
    if (ggml_cuda_win_nvml_get_free(physical_device, get_pci, &nvml_free)) {
        *free_out = ggml_cuda_win_vram_clamp_free(*free_out, nvml_free);
    }
#else
    (void) physical_device;
    (void) free_out;
#endif
}
#endif
