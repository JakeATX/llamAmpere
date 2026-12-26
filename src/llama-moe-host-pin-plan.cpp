#include "llama-moe-host-pin-plan.h"

#include <cstdint>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

size_t llama_moe_host_total_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (!GlobalMemoryStatusEx(&st)) {
        return 0;
    }
    return st.ullTotalPhys > SIZE_MAX ? SIZE_MAX : (size_t) st.ullTotalPhys;
#elif defined(_SC_PHYS_PAGES)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page  = sysconf(_SC_PAGE_SIZE);
    if (pages <= 0 || page <= 0) {
        return 0;
    }
    return (size_t) pages > SIZE_MAX / (size_t) page ? SIZE_MAX : (size_t) pages * (size_t) page;
#else
    return 0;
#endif
}
