// --heat-gate (#236): NVML loader + the wait loop. See server-heat-gate.h.

#include "server-heat-gate.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#define HEAT_GATE_HAS_DLOPEN 1
#endif

typedef int (*heat_nvml_init_t)(void);
typedef int (*heat_nvml_handle_t)(unsigned int, void **);
typedef int (*heat_nvml_temp_t)(void *, int, unsigned int *);
typedef int (*heat_nvml_shut_t)(void);
typedef int (*heat_nvml_bus_t)(const char *, void **);

static void * heat_lib_open() {
#if defined(_WIN32)
    // System32 only (no application or current folder search, so no planted copy is picked up)
    HMODULE h = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) {
        // older drivers install it only under NVSMI (absolute path)
        char path[MAX_PATH];
        const DWORD n = GetEnvironmentVariableA("ProgramW6432", path, MAX_PATH);
        if (n > 0 && n < MAX_PATH - 48) {
            std::string p = std::string(path) + "\\NVIDIA Corporation\\NVSMI\\nvml.dll";
            h = LoadLibraryExA(p.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
    }
    return (void *) h;
#elif defined(HEAT_GATE_HAS_DLOPEN)
    void * h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        h = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
    }
    return h;
#else
    return nullptr;
#endif
}

static void * heat_lib_sym(void * lib, const char * name) {
#if defined(_WIN32)
    return (void *) GetProcAddress((HMODULE) lib, name);
#elif defined(HEAT_GATE_HAS_DLOPEN)
    return dlsym(lib, name);
#else
    (void) lib;
    (void) name;
    return nullptr;
#endif
}

static void heat_lib_close(void * lib) {
#if defined(_WIN32)
    FreeLibrary((HMODULE) lib);
#elif defined(HEAT_GATE_HAS_DLOPEN)
    dlclose(lib);
#else
    (void) lib;
#endif
}

server_heat_gate_nvml::~server_heat_gate_nvml() {
    close();
}

void server_heat_gate_nvml::close() {
    if (inited && f_shut) {
        ((heat_nvml_shut_t) f_shut)();
    }
    if (lib) {
        heat_lib_close(lib);
    }
    lib    = nullptr;
    dev    = nullptr;
    f_temp = nullptr;
    f_shut = nullptr;
    inited = false;
}

bool server_heat_gate_nvml::open(int device, const std::string & pci_bus_id, std::string & err) {
    close();
    file.clear();
    if (const char * f = getenv("LLAMA_HEAT_GATE_TEMP_FILE"); f && *f) {
        file = f;
        return true;
    }
    lib = heat_lib_open();
    if (!lib) {
#if defined(_WIN32)
        err = "nvml.dll not found";
#elif defined(HEAT_GATE_HAS_DLOPEN)
        err = "libnvidia-ml not found";
#else
        err = "NVML loading not supported on this platform";
#endif
        return false;
    }
    auto f_init   = (heat_nvml_init_t)   heat_lib_sym(lib, "nvmlInit_v2");
    auto f_handle = (heat_nvml_handle_t) heat_lib_sym(lib, "nvmlDeviceGetHandleByIndex_v2");
    f_temp        = heat_lib_sym(lib, "nvmlDeviceGetTemperature");
    f_shut        = heat_lib_sym(lib, "nvmlShutdown");
    if (!f_init || !f_handle || !f_temp) {
        err = "NVML symbols missing";
        close();
        return false;
    }
    if (int rc = f_init(); rc != 0) {
        err = "nvmlInit failed, code " + std::to_string(rc);
        close();
        return false;
    }
    inited = true;
    if (!pci_bus_id.empty()) {
        auto f_bus = (heat_nvml_bus_t) heat_lib_sym(lib, "nvmlDeviceGetHandleByPciBusId_v2");
        if (!f_bus) {
            err = "NVML symbol nvmlDeviceGetHandleByPciBusId_v2 missing";
            close();
            return false;
        }
        if (int rc = f_bus(pci_bus_id.c_str(), &dev); rc != 0) {
            err = "NVML device with PCI bus id " + pci_bus_id + " not found, code " + std::to_string(rc);
            close();
            return false;
        }
        return true;
    }
    if (int rc = f_handle((unsigned int) device, &dev); rc != 0) {
        err = "NVML device " + std::to_string(device) + " not found, code " + std::to_string(rc);
        close();
        return false;
    }
    return true;
}

int server_heat_gate_nvml::read() const {
    if (!file.empty()) {
        FILE * fp = fopen(file.c_str(), "r");
        int t = -1;
        if (fp) {
            if (fscanf(fp, "%d", &t) != 1) {
                t = -1;
            }
            fclose(fp);
        }
        return t;
    }
    if (!f_temp || !dev) {
        return -1;
    }
    unsigned int t = 0;
    return ((heat_nvml_temp_t) f_temp)(dev, 0 /* NVML_TEMPERATURE_GPU */, &t) == 0 ? (int) t : -1;
}

int64_t server_heat_gate_wait(const server_heat_gate_cfg & cfg, const server_heat_gate_reader & read,
                              server_heat_gate_stats & st, const std::function<void(int)> & sleep_ms) {
    if (!cfg.enabled()) {
        return 0;
    }
    st.n_checks++;
    int t = read();
    st.last_c = t;
    if (t < 0) {
        st.n_unread++;
        return 0;
    }
    if (t < cfg.high_c) {
        return 0;
    }
    st.n_pauses++;
    int64_t waited = 0;
    while (true) {
        if (waited >= cfg.max_wait_ms) {
            st.n_timeout++;
            break;
        }
        if (sleep_ms) {
            sleep_ms(cfg.poll_ms);
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(cfg.poll_ms));
        }
        waited += cfg.poll_ms;
        t = read();
        st.last_c = t;
        if (t < 0 || t <= cfg.low_c) {
            break;
        }
    }
    st.t_wait_ms += waited;
    return waited;
}
