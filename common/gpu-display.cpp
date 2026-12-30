#include "fit.h"

#include <map>
#include <mutex>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

// The driver's own library, loaded at run time: no build or link dependency, and a machine without it gets "can't tell".
static void * nvml_sym(const char * name) {
#if defined(_WIN32)
    // System32 only: no application or current folder search, so no planted copy is picked up
    static const HMODULE lib = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return lib ? (void *) GetProcAddress(lib, name) : nullptr;
#elif defined(__linux__)
    static void * const lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    return lib ? dlsym(lib, name) : nullptr;
#else
    (void) name;
    return nullptr;
#endif
}

static int nvml_display(const std::string & pci) {
    const auto init   = (int (*)(void))                       nvml_sym("nvmlInit_v2");
    const auto shut   = (int (*)(void))                       nvml_sym("nvmlShutdown");
    const auto by_pci = (int (*)(const char *, void **))      nvml_sym("nvmlDeviceGetHandleByPciBusId_v2");
    const auto active = (int (*)(void *, unsigned int *))     nvml_sym("nvmlDeviceGetDisplayActive");
    const auto mode   = (int (*)(void *, unsigned int *))     nvml_sym("nvmlDeviceGetDisplayMode");
    if (!init || !shut || !by_pci || !active || init() != 0) {
        return -1;
    }
    int res = -1;
    void * dev = nullptr;
    if (by_pci(pci.c_str(), &dev) == 0) {
        unsigned int on = 0, plugged = 0;
        const bool active_ok = active(dev, &on) == 0;
        const bool mode_ok   = mode && mode(dev, &plugged) == 0; // newer drivers have dropped it
        if ((active_ok && on != 0) || (mode_ok && plugged != 0)) {
            res = 1;
        } else if (active_ok) {
            res = 0;
#if defined(__linux__)
            // WSL2: the desktop belongs to Windows, and it is not known whether the driver tells of it here
            if (access("/dev/dxg", F_OK) == 0) {
                res = -1;
            }
#endif
        }
    }
    shut();
    return res;
}

int common_gpu_display_active(const std::string & pci) {
    static std::mutex mu;
    static std::map<std::string, int> seen;
    std::lock_guard<std::mutex> lock(mu);
    const auto it = seen.find(pci);
    return it != seen.end() ? it->second : (seen[pci] = nvml_display(pci));
}
