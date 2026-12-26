#include "win-vram.h"

#include "ggml-impl.h"

#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#    define NOMINMAX
#endif
#include <windows.h>

#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace {

constexpr int WIN_NVML_MAX_DEVICES = 64;
constexpr int WIN_NVML_SUCCESS     = 0;

using nvml_device_t = void *;

struct nvml_memory_v1_t {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

struct nvml_memory_v2_t {
    unsigned int       version;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
};

constexpr unsigned int WIN_NVML_MEMORY_V2 = (unsigned int) (sizeof(nvml_memory_v2_t) | (2u << 24));

using nvml_init_fn_t            = int (*)(void);
using nvml_get_handle_pci_fn_t  = int (*)(const char * pci_bus_id, nvml_device_t * device);
using nvml_get_mem_v1_fn_t      = int (*)(nvml_device_t device, nvml_memory_v1_t * memory);
using nvml_get_mem_v2_fn_t      = int (*)(nvml_device_t device, nvml_memory_v2_t * memory);

struct win_nvml_state {
    std::mutex               mu;
    bool                     probed = false;
    bool                     ready  = false;
    bool                     logged = false;
    nvml_get_handle_pci_fn_t get_handle_pci = nullptr;
    nvml_get_mem_v1_fn_t     get_mem_v1     = nullptr;
    nvml_get_mem_v2_fn_t     get_mem_v2     = nullptr;
    uint8_t                  dev_state[WIN_NVML_MAX_DEVICES]  = {}; // 0 = unknown, 1 = valid, 2 = unavailable
    nvml_device_t            dev_handle[WIN_NVML_MAX_DEVICES] = {};

    // Intentionally leak the loaded module and skip nvmlShutdown() at process exit to avoid
    // Windows DLL loader-lock deadlocks during DllMain / static-destructor teardown.
    bool ensure_init_locked() {
        if (probed) {
            return ready;
        }
        probed = true;
        if (!ggml_cuda_win_nvml_enabled_from_env(std::getenv("GGML_CUDA_WIN_NVML"))) {
            GGML_LOG_INFO("%s: Windows NVML free-VRAM clamp disabled via GGML_CUDA_WIN_NVML\n", __func__);
            return false;
        }
        HMODULE mod = LoadLibraryA("nvml.dll");
        if (mod == nullptr) {
            GGML_LOG_DEBUG("%s: nvml.dll not available; falling back to cudaMemGetInfo()\n", __func__);
            return false;
        }
        auto init_fn = reinterpret_cast<nvml_init_fn_t>(
                reinterpret_cast<void *>(GetProcAddress(mod, "nvmlInit_v2")));
        if (init_fn == nullptr) {
            init_fn = reinterpret_cast<nvml_init_fn_t>(
                    reinterpret_cast<void *>(GetProcAddress(mod, "nvmlInit")));
        }
        get_handle_pci = reinterpret_cast<nvml_get_handle_pci_fn_t>(
                reinterpret_cast<void *>(GetProcAddress(mod, "nvmlDeviceGetHandleByPciBusId_v2")));
        if (get_handle_pci == nullptr) {
            get_handle_pci = reinterpret_cast<nvml_get_handle_pci_fn_t>(
                    reinterpret_cast<void *>(GetProcAddress(mod, "nvmlDeviceGetHandleByPciBusId")));
        }
        get_mem_v2 = reinterpret_cast<nvml_get_mem_v2_fn_t>(
                reinterpret_cast<void *>(GetProcAddress(mod, "nvmlDeviceGetMemoryInfo_v2")));
        get_mem_v1 = reinterpret_cast<nvml_get_mem_v1_fn_t>(
                reinterpret_cast<void *>(GetProcAddress(mod, "nvmlDeviceGetMemoryInfo")));

        if (init_fn == nullptr || get_handle_pci == nullptr || (get_mem_v2 == nullptr && get_mem_v1 == nullptr)) {
            GGML_LOG_DEBUG("%s: nvml.dll missing required entry points; falling back to cudaMemGetInfo()\n", __func__);
            return false;
        }
        const int rc = init_fn();
        if (rc != WIN_NVML_SUCCESS) {
            GGML_LOG_DEBUG("%s: nvmlInit failed (rc=%d); falling back to cudaMemGetInfo()\n", __func__, rc);
            return false;
        }
        ready = true;
        return true;
    }

    nvml_device_t get_handle_locked(int physical_device, bool (*get_pci_fn)(int, char *, int)) {
        if (physical_device < 0 || physical_device >= WIN_NVML_MAX_DEVICES) {
            return nullptr;
        }
        if (dev_state[physical_device] == 1) {
            return dev_handle[physical_device];
        }
        if (dev_state[physical_device] == 2) {
            return nullptr;
        }
        if (get_pci_fn == nullptr) {
            return nullptr;
        }
        char pci_id[64] = {};
        if (!get_pci_fn(physical_device, pci_id, (int) sizeof(pci_id)) || pci_id[0] == '\0') {
            dev_state[physical_device] = 2;
            return nullptr;
        }
        nvml_device_t handle = nullptr;
        const int rc = get_handle_pci(pci_id, &handle);
        if (rc != WIN_NVML_SUCCESS || handle == nullptr) {
            GGML_LOG_DEBUG("%s: nvmlDeviceGetHandleByPciBusId(%s) failed (rc=%d)\n", __func__, pci_id, rc);
            dev_state[physical_device] = 2;
            return nullptr;
        }
        dev_handle[physical_device] = handle;
        dev_state[physical_device]  = 1;
        return handle;
    }
};

win_nvml_state & get_win_nvml_state() {
    static win_nvml_state * s = new win_nvml_state();
    return *s;
}

} // namespace

bool ggml_cuda_win_nvml_get_free(
        int physical_device,
        bool (*get_pci_fn)(int dev, char * buf, int len),
        size_t * nvml_free_out) {
    if (nvml_free_out == nullptr) {
        return false;
    }
    auto & st = get_win_nvml_state();
    nvml_device_t handle = nullptr;
    nvml_get_mem_v2_fn_t mem_v2_fn = nullptr;
    nvml_get_mem_v1_fn_t mem_v1_fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.ensure_init_locked()) {
            return false;
        }
        handle = st.get_handle_locked(physical_device, get_pci_fn);
        if (handle == nullptr) {
            return false;
        }
        mem_v2_fn = st.get_mem_v2;
        mem_v1_fn = st.get_mem_v1;
    }

    unsigned long long free_bytes = 0;
    bool ok = false;
    if (mem_v2_fn != nullptr) {
        nvml_memory_v2_t m2{};
        m2.version = WIN_NVML_MEMORY_V2;
        if (mem_v2_fn(handle, &m2) == WIN_NVML_SUCCESS) {
            free_bytes = m2.free;
            ok = true;
        }
    }
    if (!ok && mem_v1_fn != nullptr) {
        nvml_memory_v1_t m1{};
        if (mem_v1_fn(handle, &m1) == WIN_NVML_SUCCESS) {
            free_bytes = m1.free;
            ok = true;
        }
    }
    if (!ok) {
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.logged) {
            st.logged = true;
            GGML_LOG_INFO("%s: Windows device-wide NVML free-VRAM clamp active (dev %d, free=%.1f MiB; GGML_CUDA_WIN_NVML=0 disables)\n",
                    __func__, physical_device, (double) free_bytes / (1024.0 * 1024.0));
        }
    }
    *nvml_free_out = (size_t) free_bytes;
    return true;
}

#else

bool ggml_cuda_win_nvml_get_free(
        int physical_device,
        bool (*get_pci_fn)(int dev, char * buf, int len),
        size_t * nvml_free_out) {
    (void) physical_device;
    (void) get_pci_fn;
    (void) nvml_free_out;
    return false;
}

#endif
