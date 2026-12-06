#pragma once

// Heat gate between prompt chunks (--heat-gate HIGH[,LOW]; opt-in, default off).
//
// Before each decode chunk that carries prompt tokens the server reads the GPU temperature. At or above HIGH it
// pauses and polls until the temperature is at or below LOW (hysteresis), or until the wait cap is reached. It never
// changes what is computed, only when: prompt chunks run in the same order with the same contents.
//
// The temperature comes from NVML, loaded at run time (server-heat-gate.cpp: dlopen of libnvidia-ml.so.1 on Linux,
// LoadLibrary of nvml.dll on Windows), so there is no build or link dependency. With the gate off nothing is loaded.
// For tests, LLAMA_HEAT_GATE_TEMP_FILE=<path> makes the gate read an integer temperature from that file instead.

#include <cstdint>
#include <functional>
#include <string>

struct server_heat_gate_cfg {
    int   high_c      = 0;      // pause at or above this temperature (C); 0 = gate off
    int   low_c       = 0;      // resume at or below this temperature (C)
    int   device      = 0;      // GPU index among the server's GPU devices (CUDA order)
    int   poll_ms     = 250;    // poll interval while paused
    int   max_wait_ms = 120000; // give up waiting after this long and run the chunk anyway (never hang)

    bool enabled() const { return high_c > 0; }
};

// temperature source: returns the temperature in C, or -1 if it cannot be read
using server_heat_gate_reader = std::function<int()>;

// NVML temperature reader (or the test file override). Loads nothing until open() is called.
struct server_heat_gate_nvml {
    server_heat_gate_nvml() = default;
    ~server_heat_gate_nvml();
    server_heat_gate_nvml(const server_heat_gate_nvml &) = delete;
    server_heat_gate_nvml & operator=(const server_heat_gate_nvml &) = delete;

    // pci_bus_id (the CUDA device's bus id, e.g. "0000:01:00.0") picks the NVML device; empty = NVML index `device`.
    // false + err on failure; then read() returns -1 and nothing stays loaded
    bool open(int device, const std::string & pci_bus_id, std::string & err);
    int  read() const;
    void close();

    void *      lib    = nullptr; // HMODULE on Windows, dlopen handle elsewhere
    void *      dev    = nullptr; // nvmlDevice_t
    void *      f_temp = nullptr; // nvmlDeviceGetTemperature
    void *      f_shut = nullptr; // nvmlShutdown
    bool        inited = false;
    std::string file;             // test override
};

struct server_heat_gate_stats {
    uint64_t n_checks  = 0; // chunks checked
    uint64_t n_pauses  = 0; // chunks that waited
    uint64_t n_timeout = 0; // waits that hit the cap
    uint64_t n_unread  = 0; // checks where the temperature could not be read (chunk ran without waiting)
    int64_t  t_wait_ms = 0; // total time spent waiting
    int      last_c    = -1;
};

// One check before a prompt chunk. Waits (blocking) while the temperature is >= high, until it is <= low or the cap
// is hit. `sleep_ms` is injectable for tests (empty = real sleep). Returns the time waited (ms).
int64_t server_heat_gate_wait(const server_heat_gate_cfg & cfg, const server_heat_gate_reader & read,
                              server_heat_gate_stats & st, const std::function<void(int)> & sleep_ms = {});
