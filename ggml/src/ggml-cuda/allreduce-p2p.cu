#include "allreduce-p2p.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "ggml-impl.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static constexpr uint64_t AR_P2P_CANARY_0TO1 = 0xA55A0123456789EFULL;
static constexpr uint64_t AR_P2P_CANARY_1TO0 = 0x5AA5FEDCBA987610ULL;

static __global__ void ggml_cuda_ar_p2p_canary_write_kernel(uint64_t * peer_ptr, uint64_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *peer_ptr = val;
        __threadfence_system();
    }
}

static bool ggml_cuda_ar_p2p_enable_pair(int src, int dst, bool * newly_enabled, char * diag_buf, size_t diag_cap) {
    *newly_enabled = false;
    ggml_cuda_set_device(src);
    cudaError_t err = cudaDeviceEnablePeerAccess(dst, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void) cudaGetLastError();
        return true;
    }
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        std::snprintf(diag_buf, diag_cap, "cudaDeviceEnablePeerAccess(%d->%d) failed: %s",
                      src, dst, cudaGetErrorString(err));
        return false;
    }
    *newly_enabled = true;
    return true;
}

static bool ggml_cuda_ar_p2p_verify_canary(const int devices[2], char * diag_buf, size_t diag_cap) {
    constexpr size_t copy_n = 1024; // 4 KiB copy-engine canary
    const size_t alloc_bytes = copy_n * sizeof(uint32_t);
    uint64_t * d_canary[2] = { nullptr, nullptr };
    bool ok = true;

    for (int i = 0; i < 2 && ok; ++i) {
        ggml_cuda_set_device(devices[i]);
        cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&d_canary[i]), alloc_bytes);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            std::snprintf(diag_buf, diag_cap, "canary cudaMalloc on dev %d failed: %s",
                          devices[i], cudaGetErrorString(err));
            ok = false;
            break;
        }
        err = cudaMemset(d_canary[i], 0, alloc_bytes);
        if (err == cudaSuccess) {
            err = cudaDeviceSynchronize();
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            std::snprintf(diag_buf, diag_cap, "canary init on dev %d failed: %s",
                          devices[i], cudaGetErrorString(err));
            ok = false;
        }
    }

    if (ok) {
        ggml_cuda_set_device(devices[0]);
        ggml_cuda_ar_p2p_canary_write_kernel<<<1, 1>>>(d_canary[1], AR_P2P_CANARY_0TO1);
        cudaError_t e0 = cudaGetLastError();

        ggml_cuda_set_device(devices[1]);
        ggml_cuda_ar_p2p_canary_write_kernel<<<1, 1>>>(d_canary[0], AR_P2P_CANARY_1TO0);
        cudaError_t e1 = cudaGetLastError();

        if (e0 != cudaSuccess || e1 != cudaSuccess) {
            (void) cudaGetLastError();
            std::snprintf(diag_buf, diag_cap, "canary kernel launch failed (%s / %s)",
                          cudaGetErrorString(e0), cudaGetErrorString(e1));
            ok = false;
        }
    }

    if (ok) {
        ggml_cuda_set_device(devices[0]);
        cudaError_t s0 = cudaDeviceSynchronize();
        ggml_cuda_set_device(devices[1]);
        cudaError_t s1 = cudaDeviceSynchronize();

        uint64_t h0 = 0, h1 = 0;
        cudaError_t c0 = s0 == cudaSuccess && s1 == cudaSuccess
            ? cudaMemcpy(&h0, d_canary[0], sizeof(h0), cudaMemcpyDeviceToHost)
            : (s0 != cudaSuccess ? s0 : s1);
        cudaError_t c1 = c0 == cudaSuccess
            ? cudaMemcpy(&h1, d_canary[1], sizeof(h1), cudaMemcpyDeviceToHost)
            : c0;

        if (c0 != cudaSuccess || c1 != cudaSuccess) {
            (void) cudaGetLastError();
            std::snprintf(diag_buf, diag_cap, "canary readback failed (%s / %s)",
                          cudaGetErrorString(c0), cudaGetErrorString(c1));
            ok = false;
        } else if (h0 != AR_P2P_CANARY_1TO0 || h1 != AR_P2P_CANARY_0TO1) {
            std::snprintf(diag_buf, diag_cap,
                          "canary data mismatch (got 0x%llx/0x%llx; BAR1 P2P blocked by IOMMU/ACS)",
                          (unsigned long long) h0, (unsigned long long) h1);
            ok = false;
        }
    }

#if !defined(GGML_CUDA_NO_PEER_COPY)
    if (ok) {
        // Also verify bidirectional cudaMemcpyPeerAsync for large copy-engine reductions.
        uint32_t pat_a[copy_n];
        uint32_t pat_b[copy_n];
        uint32_t got[copy_n];
        for (size_t k = 0; k < copy_n; ++k) {
            pat_a[k] = 0x9E3779B9u * static_cast<uint32_t>(k + 1) ^ 0xA55A0102u;
            pat_b[k] = ~pat_a[k] * 0x85EBCA6Bu + static_cast<uint32_t>(k);
        }
        auto chk = [&](cudaError_t e, const char * step) {
            if (e != cudaSuccess) {
                (void) cudaGetLastError();
                std::snprintf(diag_buf, diag_cap, "peer copy canary %s failed: %s", step, cudaGetErrorString(e));
                ok = false;
                return false;
            }
            return true;
        };
        ggml_cuda_set_device(devices[0]);
        if (chk(cudaMemcpy(d_canary[0], pat_a, alloc_bytes, cudaMemcpyHostToDevice), "h2d0")) {
            ggml_cuda_set_device(devices[1]);
            if (chk(cudaMemcpy(d_canary[1], pat_b, alloc_bytes, cudaMemcpyHostToDevice), "h2d1") &&
                chk(cudaMemcpyPeer(d_canary[1], devices[1], d_canary[0], devices[0], alloc_bytes), "copy0->1") &&
                chk(cudaDeviceSynchronize(), "sync1") &&
                chk(cudaMemcpy(got, d_canary[1], alloc_bytes, cudaMemcpyDeviceToHost), "d2h1")) {
                if (std::memcmp(got, pat_a, alloc_bytes) != 0) {
                    std::snprintf(diag_buf, diag_cap, "peer copy canary mismatch 0->1 (IOMMU/ACS?)");
                    ok = false;
                }
            }
        }
        if (ok) {
            ggml_cuda_set_device(devices[1]);
            if (chk(cudaMemcpy(d_canary[1], pat_b, alloc_bytes, cudaMemcpyHostToDevice), "h2d1_b") &&
                chk(cudaMemcpyPeer(d_canary[0], devices[0], d_canary[1], devices[1], alloc_bytes), "copy1->0")) {
                ggml_cuda_set_device(devices[0]);
                if (chk(cudaDeviceSynchronize(), "sync0") &&
                    chk(cudaMemcpy(got, d_canary[0], alloc_bytes, cudaMemcpyDeviceToHost), "d2h0")) {
                    if (std::memcmp(got, pat_b, alloc_bytes) != 0) {
                        std::snprintf(diag_buf, diag_cap, "peer copy canary mismatch 1->0 (IOMMU/ACS?)");
                        ok = false;
                    }
                }
            }
        }
    }
#endif // !defined(GGML_CUDA_NO_PEER_COPY)

    for (int i = 0; i < 2; ++i) {
        if (d_canary[i] != nullptr) {
            ggml_cuda_set_device(devices[i]);
            (void) cudaFree(d_canary[i]);
        }
    }
    return ok;
}

bool ggml_cuda_ar_p2p_init(
        ggml_cuda_ar_p2p_state * state,
        const int                devices[2],
        size_t                   buf_bytes,
        size_t                   copy_bytes,
        int                      mode,
        char                   * diag_buf,
        size_t                   diag_cap) {
    // Keep P2P BAR1 scratch compact (default <= 4 MiB stage+send / <= 5 MiB incl. dev_tmp)
    // so cards with 256 MiB non-ReBAR BAR1 apertures never suffer BAR1 mapping exhaustion.
    size_t p2p_copy_cap = GGML_CUDA_AR_P2P_MAX_COPY_BYTES;
    if (const char * cap_env = std::getenv("GGML_CUDA_AR_P2P_COPY_MAX_BYTES"); cap_env && cap_env[0] != '\0') {
        const char * start = cap_env;
        while (*start == ' ' || *start == '\t') {
            ++start;
        }
        if (std::isdigit(static_cast<unsigned char>(*start))) {
            errno = 0;
            char * end = nullptr;
            const unsigned long long parsed = std::strtoull(start, &end, 10);
            while (end && (*end == ' ' || *end == '\t')) {
                ++end;
            }
            if (errno != ERANGE && end != start && *end == '\0' && parsed >= 256ull * 1024ull) {
                p2p_copy_cap = static_cast<size_t>(parsed) & ~size_t(4095);
            }
        }
    }
    const size_t eff_copy_bytes = std::min(copy_bytes, p2p_copy_cap) & ~size_t(4095);

    *state = {};
    state->devices[0]  = devices[0];
    state->devices[1]  = devices[1];
    state->n_slots     = GGML_CUDA_AR_P2P_POOL_SIZE;
    state->buf_bytes   = buf_bytes;
    state->copy_bytes  = eff_copy_bytes;
    if (diag_buf && diag_cap > 0) {
        diag_buf[0] = '\0';
    }

    if (mode == 0) {
        std::snprintf(diag_buf, diag_cap, "disabled via GGML_CUDA_AR_P2P=0");
        return false;
    }

    if (devices[0] == devices[1]) {
        std::snprintf(diag_buf, diag_cap, "identical device IDs (%d)", devices[0]);
        return false;
    }

    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        std::snprintf(diag_buf, diag_cap, "virtual CUDA devices active");
        return false;
    }

    if (ggml_cuda_is_peer_broken(devices[0], devices[1])) {
        std::snprintf(diag_buf, diag_cap, "peer pair %d<->%d rejected by backend P2P probe",
                      devices[0], devices[1]);
        return false;
    }

    int can01 = 0, can10 = 0;
    cudaError_t q0 = cudaDeviceCanAccessPeer(&can01, devices[0], devices[1]);
    cudaError_t q1 = cudaDeviceCanAccessPeer(&can10, devices[1], devices[0]);
    if (q0 != cudaSuccess || q1 != cudaSuccess || can01 == 0 || can10 == 0) {
        (void) cudaGetLastError();
        std::snprintf(diag_buf, diag_cap,
                      "cudaDeviceCanAccessPeer(%d<->%d)=%d/%d (no PCIe P2P / NVLink path)",
                      devices[0], devices[1], can01, can10);
        return false;
    }

    bool newly01 = false, newly10 = false;
    auto disable_newly_enabled = [&]() {
        if (newly01) { ggml_cuda_set_device(devices[0]); (void) cudaDeviceDisablePeerAccess(devices[1]); }
        if (newly10) { ggml_cuda_set_device(devices[1]); (void) cudaDeviceDisablePeerAccess(devices[0]); }
        (void) cudaGetLastError();
    };

    if (!ggml_cuda_ar_p2p_enable_pair(devices[0], devices[1], &newly01, diag_buf, diag_cap) ||
        !ggml_cuda_ar_p2p_enable_pair(devices[1], devices[0], &newly10, diag_buf, diag_cap)) {
        disable_newly_enabled();
        return false;
    }

    if (!ggml_cuda_ar_p2p_verify_canary(devices, diag_buf, diag_cap)) {
        disable_newly_enabled();
        return false;
    }

    int native_atomic = 0;
    if (cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported, devices[0], devices[1]) != cudaSuccess) {
        (void) cudaGetLastError();
        native_atomic = 0;
    }
    state->native_atomic = native_atomic != 0;

    const size_t stage_bytes   = (size_t) state->n_slots * buf_bytes;
    const size_t arrival_bytes = (size_t) state->n_slots *
        GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS * GGML_CUDA_AR_LOCKSTEP_ARRIVAL_STRIDE;
    const size_t counter_bytes = (size_t) state->n_slots *
        GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS * sizeof(uint32_t);

    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(devices[i]);
        cudaError_t e1 = cudaMalloc(reinterpret_cast<void **>(&state->dev_stage[i]), stage_bytes);
        cudaError_t e2 = e1 == cudaSuccess ? cudaMalloc(reinterpret_cast<void **>(&state->dev_arrival[i]), arrival_bytes) : e1;
        cudaError_t e3 = e2 == cudaSuccess ? cudaMalloc(reinterpret_cast<void **>(&state->dev_counter[i]), counter_bytes) : e2;
#if defined(GGML_CUDA_NO_PEER_COPY)
        cudaError_t e4 = e3;
        state->dev_send[i] = nullptr;
#else
        cudaError_t e4 = e3 == cudaSuccess ? cudaMalloc(reinterpret_cast<void **>(&state->dev_send[i]), state->copy_bytes) : e3;
#endif
        cudaError_t e5 = e4 == cudaSuccess ? cudaMemset(state->dev_arrival[i], 0, arrival_bytes) : e4;
        cudaError_t e6 = e5 == cudaSuccess ? cudaMemset(state->dev_counter[i], 0, counter_bytes) : e5;
        cudaError_t e7 = e6 == cudaSuccess ? cudaDeviceSynchronize() : e6;
        if (e7 != cudaSuccess) {
            (void) cudaGetLastError();
            std::snprintf(diag_buf, diag_cap, "VRAM ring allocation failed on dev %d: %s",
                          devices[i], cudaGetErrorString(e7));
            ggml_cuda_ar_p2p_free(state);
            disable_newly_enabled();
            return false;
        }
    }

    state->enabled = true;
    std::snprintf(diag_buf, diag_cap, "devices %d<->%d verified (%s, %zu KiB stage + %zu KiB send/GPU)",
                  devices[0], devices[1],
#if defined(GGML_CUDA_NO_PEER_COPY)
                  state->native_atomic ? "NVLink / kernel-only P2P (NO_PEER_COPY)" : "PCIe posted peer-push (NO_PEER_COPY)",
#else
                  state->native_atomic ? "NVLink / native-atomic P2P" : "PCIe posted peer-push",
#endif
                  stage_bytes >> 10,
#if defined(GGML_CUDA_NO_PEER_COPY)
                  (size_t) 0
#else
                  state->copy_bytes >> 10
#endif
                  );
    return true;
}

size_t ggml_cuda_ar_p2p_vram_bytes(const ggml_cuda_ar_p2p_state * state) {
    if (!state || !state->enabled) {
        return 0;
    }
    const size_t stage_bytes = (size_t) state->n_slots * state->buf_bytes;
    const size_t arrival_bytes = (size_t) state->n_slots *
        GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS * GGML_CUDA_AR_LOCKSTEP_ARRIVAL_STRIDE;
    const size_t counter_bytes = (size_t) state->n_slots *
        GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS * sizeof(uint32_t);
    const size_t send_bytes = state->dev_send[0] ? state->copy_bytes : 0;
    return stage_bytes + arrival_bytes + counter_bytes + send_bytes;
}

void ggml_cuda_ar_p2p_free(ggml_cuda_ar_p2p_state * state) {
    if (!state) {
        return;
    }
    for (int i = 0; i < 2; ++i) {
        if (state->dev_stage[i] || state->dev_arrival[i] || state->dev_counter[i] || state->dev_send[i]) {
            ggml_cuda_set_device(state->devices[i]);
            if (state->dev_stage[i]) {
                (void) cudaFree(state->dev_stage[i]);
                state->dev_stage[i] = nullptr;
            }
            if (state->dev_arrival[i]) {
                (void) cudaFree(state->dev_arrival[i]);
                state->dev_arrival[i] = nullptr;
            }
            if (state->dev_counter[i]) {
                (void) cudaFree(state->dev_counter[i]);
                state->dev_counter[i] = nullptr;
            }
            if (state->dev_send[i]) {
                (void) cudaFree(state->dev_send[i]);
                state->dev_send[i] = nullptr;
            }
        }
    }
    state->enabled = false;
}

int ggml_cuda_ar_p2p_next_slot(
        ggml_cuda_ar_p2p_state * state,
        int                      capture_n,
        int                    * capture_idx) {
    int slot = 0;
    if (capture_n > 0) {
        GGML_ASSERT(capture_idx != nullptr && *capture_idx < capture_n);
        slot = ggml_cuda_ar_lockstep_graph_slot(*capture_idx, capture_n);
        (*capture_idx)++;
    } else {
        // Alternate {1, 2} eagerly so capture-start slot 0 is never dirty and two consecutive
        // calls never share a slot (the peer's Phase 2 barrier guarantees completion of N before N+2).
        slot = (state->last_slot == 1) ? 2 : 1;
    }
    state->last_slot = slot;
    return slot;
}

void ggml_cuda_ar_p2p_copy_peer_chunks(
        int          dst_dev,
        void       * dst_ptr,
        int          src_dev,
        const void * src_ptr,
        size_t       nbytes,
        size_t       chunk_bytes,
        cudaStream_t stream) {
#if defined(GGML_CUDA_NO_PEER_COPY)
    GGML_UNUSED(dst_dev);
    GGML_UNUSED(dst_ptr);
    GGML_UNUSED(src_dev);
    GGML_UNUSED(src_ptr);
    GGML_UNUSED(nbytes);
    GGML_UNUSED(chunk_bytes);
    GGML_UNUSED(stream);
    GGML_ABORT("ggml_cuda_ar_p2p_copy_peer_chunks called while GGML_CUDA_NO_PEER_COPY is enabled");
#else
    for (size_t offset = 0; offset < nbytes; offset += chunk_bytes) {
        const size_t this_bytes = std::min(chunk_bytes, nbytes - offset);
        CUDA_CHECK(cudaMemcpyPeerAsync(
            static_cast<char *>(dst_ptr) + offset, dst_dev,
            static_cast<const char *>(src_ptr) + offset, src_dev,
            this_bytes, stream));
    }
#endif
}

#else // GGML_USE_HIP || GGML_USE_MUSA

bool ggml_cuda_ar_p2p_init(
        ggml_cuda_ar_p2p_state * state,
        const int                devices[2],
        size_t,
        size_t,
        int,
        char                   * diag_buf,
        size_t                   diag_cap) {
    *state = {};
    state->devices[0] = devices[0];
    state->devices[1] = devices[1];
    if (diag_buf && diag_cap > 0) {
        std::snprintf(diag_buf, diag_cap, "P2P AllReduce is CUDA-only");
    }
    return false;
}

void ggml_cuda_ar_p2p_free(ggml_cuda_ar_p2p_state * state) {
    if (state) {
        state->enabled = false;
    }
}

size_t ggml_cuda_ar_p2p_vram_bytes(const ggml_cuda_ar_p2p_state *) {
    return 0;
}

int ggml_cuda_ar_p2p_next_slot(ggml_cuda_ar_p2p_state *, int, int *) {
    return 1;
}

void ggml_cuda_ar_p2p_copy_peer_chunks(
        int, void *, int, const void *, size_t, size_t, cudaStream_t) {
}

#endif
