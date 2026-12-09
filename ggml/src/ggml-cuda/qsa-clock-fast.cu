#include "qsa-clock-fast.cuh"
#include "../ggml-sjkvarn.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static bool qsa_clock_fast_eq_ci(const char * a, const char * b) {
    while (*a != '\0' && *b != '\0') {
        if (tolower((unsigned char) *a) != tolower((unsigned char) *b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

int ggml_cuda_qsa_clock_fast_mode() {
    static const int mode = []() -> int {
        const char * e = getenv("GGML_CUDA_QSA_CLOCK_FAST");
        if (e == nullptr || e[0] == '\0') {
            return 0;
        }
        if (qsa_clock_fast_eq_ci(e, "0") || qsa_clock_fast_eq_ci(e, "off") ||
            qsa_clock_fast_eq_ci(e, "false") || qsa_clock_fast_eq_ci(e, "no")) {
            return 0;
        }
        if (qsa_clock_fast_eq_ci(e, "2")) {
            return 2;
        }
        if (qsa_clock_fast_eq_ci(e, "1") || qsa_clock_fast_eq_ci(e, "on") ||
            qsa_clock_fast_eq_ci(e, "true") || qsa_clock_fast_eq_ci(e, "yes")) {
            return 1;
        }
        GGML_LOG_WARN("[QSA-CLOCK-FAST] unrecognized GGML_CUDA_QSA_CLOCK_FAST='%s'; staying off\n", e);
        return 0;
    }();
    return mode;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Single-CTA CLOCK resolve with read-first hit path (skips atomics on already-stamped hits)
// and warp-aggregated victim allocation in the disjoint-slot CLOCK sweep.
static __global__ void __launch_bounds__(1024, 1) qsa_clock_resolve_fast(
        ggml_cuda_qsa_clock_map m,
        const int32_t * __restrict__ desc,
        const int32_t * __restrict__ ids,
        size_t ids_pitch,
        int width,
        int queries,
        const char * __restrict__ mask,
        size_t mask_pitch,
        int mask_n,
        int mask_kind) {
    __shared__ uint32_t epoch, assigned, hand;
    if (threadIdx.x == 0) {
        epoch = m.ctl[0] + 1;
        m.ctl[0] = epoch;
        m.ctl[2] = 0;
        m.ctl[3] = 1;
        assigned = 0;
        hand = m.ctl[1];
    }
    __syncthreads();
    if (epoch == 0) {
        for (uint32_t i = threadIdx.x; i < m.slots; i += blockDim.x) {
            m.stamp[i] = ~0u;
        }
        __syncthreads();
    }

    const int S = desc[GGML_SJKVARN_DESC_S];
    const int B = desc[GGML_SJKVARN_DESC_B];
    const int has_table = desc[GGML_SJKVARN_DESC_TABLE];
    const int total = width * queries;

    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        const int q = i / width;
        const int col = i % width;
        const int p = reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(ids) + size_t(q) * ids_pitch)[col];
        if (p < S || p >= B || p >= mask_n) {
            continue;
        }
        if (mask_kind == 0) {
            if (__half2float(reinterpret_cast<const half *>(mask + size_t(q) * mask_pitch)[p]) == -INFINITY) {
                continue;
            }
        } else if (mask_kind == 1) {
            const uint32_t w = reinterpret_cast<const uint32_t *>(mask + size_t(q) * mask_pitch)[p >> 5];
            if (((w >> (p & 31)) & 1u) == 0u) {
                continue;
            }
        }
        const int rel = p - S;
        const int g = rel >> 7;
        const int record = has_table ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
        if (record < 0 || uint32_t(record) >= m.records) {
            atomicExch(m.ctl + 4, 1u);
            continue;
        }
        const int page = (record << 5) + ((rel & 127) >> 2);
        int slot = __ldcg(m.table + page);
        if (slot >= 0) {
            if (__ldcg(m.stamp + slot) != epoch) {
                atomicExch(m.ref + slot, 1);
                atomicExch(m.stamp + slot, epoch);
            }
            continue;
        }
        if (slot == -2) {
            continue;
        }
        slot = atomicCAS(m.table + page, -1, -2);
        if (slot == -1) {
            const uint32_t miss = atomicAdd(m.ctl + 2, 1u);
            if (miss < m.slots) {
                m.miss_page[miss] = page;
            }
        } else if (slot >= 0) {
            if (__ldcg(m.stamp + slot) != epoch) {
                atomicExch(m.ref + slot, 1);
                atomicExch(m.stamp + slot, epoch);
            }
        }
    }
    __syncthreads();

    const uint32_t n_miss = m.ctl[2];
    if (n_miss > m.slots || m.ctl[4]) {
        if (threadIdx.x == 0) {
            printf("QSA CLOCK: selection exceeds resident capacity or record bounds\n");
            __trap();
        }
        return;
    }

    const uint32_t lanes = min(uint32_t(blockDim.x), m.slots);
    const int lane_id = threadIdx.x & 31;
    const uint32_t lane_lt_mask = (1u << lane_id) - 1u;
    uint32_t scanned = 0;

    // Each sweep visits disjoint slots (lanes <= m.slots), so m.ref updates need no atomics.
    // All warps observe the same `assigned` snapshot before any warp updates it in the next sweep.
    while (scanned < 3 * m.slots + lanes) {
        if (assigned >= n_miss) {
            break;
        }
        __syncthreads();
        const uint32_t slot = (hand + scanned + threadIdx.x) % m.slots;
        bool cand = false;
        if (threadIdx.x < lanes && __ldcg(m.stamp + slot) != epoch) {
            if (m.ref[slot] != 0) {
                m.ref[slot] = 0;
            } else {
                cand = true;
            }
        }
        const uint32_t wmask = __ballot_sync(0xffffffffu, cand);
        uint32_t base = 0;
        if (wmask != 0u) {
            const int leader = __ffs(wmask) - 1;
            if (lane_id == leader) {
                base = atomicAdd(&assigned, (uint32_t) __popc(wmask));
            }
            base = __shfl_sync(0xffffffffu, base, leader);
        }
        if (cand) {
            const uint32_t item = base + (uint32_t) __popc(wmask & lane_lt_mask);
            if (item < n_miss) {
                const int old = m.tags[slot];
                if (old >= 0) {
                    m.table[old] = -1;
                }
                const int page = m.miss_page[item];
                m.tags[slot] = page;
                m.stamp[slot] = epoch;
                m.ref[slot] = 1;
                m.miss_slot[item] = slot;
                m.table[page] = slot;
            }
        }
        scanned += lanes;
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if (assigned < n_miss) {
            m.ctl[4] = 1;
            printf("QSA CLOCK: all slots are protected by this selection\n");
            __trap();
        }
        m.ctl[1] = (hand + scanned) % m.slots;
        reinterpret_cast<unsigned long long *>(m.ctl + 8)[0] += n_miss;
        reinterpret_cast<unsigned long long *>(m.ctl + 10)[0] += uint64_t(width) * queries;
        reinterpret_cast<unsigned long long *>(m.ctl + 12)[0] += 1;
    }
}

// Coalesced 128-bit host-PCIe read and 64-bit VRAM write for 4-cell QSA pages (D=256, G=128, 4/4 bits).
// Bit-exact match to qsa_clock_copy_page().
static __global__ void __launch_bounds__(128) qsa_clock_copy_misses_fast(ggml_cuda_qsa_clock_map m) {
    const uint32_t n_miss = m.ctl[2];
    const int tid = threadIdx.x;
    const int head = blockIdx.y;
    const size_t head_stride = m.stride / m.heads;

    __shared__ uint32_t sv[256];

    for (uint32_t i = blockIdx.x; i < n_miss; i += gridDim.x) {
        const int page = m.miss_page[i];
        const int slot = m.miss_slot[i];
        const int record = page >> 5;
        const int first = (page & 31) << 2;
        const int s = first >> 4;
        const int tt_hi = (first >> 3) & 1;
        const int pair = (first >> 1) & 3;

        const char * __restrict__ src = m.host + size_t(record) * m.stride + size_t(head) * head_stride;
        char * __restrict__ dst = m.card + (size_t(slot) * m.heads + head) * GGML_QSA_PAGE_HEAD_BYTES;

        // Issue all PCIe loads (V strip, K tiles, and token scales) before synchronizing.
        const uint4 v4 = reinterpret_cast<const uint4 *>(src + 16384 + s * 2048)[tid];

        uint4 kw{};
        const int kc = tid >> 2;
        const int kk = tid & 3;
        if (tid < 64) {
            const int tt_lo = (first & 7) + kk;
            kw = *reinterpret_cast<const uint4 *>(src + s * 2048 + (kc * 32 + 4 * tt_lo) * 4);
        }

        uint2 sc{};
        if (tid < 3) {
            const int soff = (tid == 0) ? 33792 : (tid == 1 ? 34560 : 34816);
            sc = *reinterpret_cast<const uint2 *>(src + soff + first * 2);
        }

        sv[2 * tid]     = (pair == 0) ? v4.x : v4.z;
        sv[2 * tid + 1] = (pair == 0) ? v4.y : v4.w;
        __syncthreads();

        if (tid < 64) {
            const int sh_k = 4 * tt_hi;
            const uint32_t kw_arr[4] = { kw.x, kw.y, kw.z, kw.w };
            uint32_t lo = 0;
            uint32_t hi = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = kw_arr[j];
                const uint32_t b_lo = ((u >> sh_k) & 0x0Fu) | (((u >> (sh_k + 16)) & 0x0Fu) << 4);
                const uint32_t b_hi = ((u >> (sh_k + 8)) & 0x0Fu) | (((u >> (sh_k + 24)) & 0x0Fu) << 4);
                lo |= b_lo << (8 * j);
                hi |= b_hi << (8 * j);
            }
            *reinterpret_cast<uint2 *>(dst + kk * 128 + kc * 8) = make_uint2(lo, hi);
            if (tid < 3) {
                *reinterpret_cast<uint2 *>(dst + 1024 + tid * 8) = sc;
            }
        } else {
            const int vt = tid - 64;
            const int vk = vt >> 4;
            const int vc = vt & 15;
            const int half_k = vk >> 1;
            const int sh_v = 4 * (2 * tt_hi + 4 * (vk & 1));
            const int sv_base = vc * 16 + half_k;
            uint32_t lo = 0;
            uint32_t hi = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u0 = sv[sv_base + 4 * j];
                const uint32_t u1 = sv[sv_base + 4 * j + 2];
                const uint32_t b_lo = ((u0 >> sh_v) & 0x0Fu) | (((u1 >> sh_v) & 0x0Fu) << 4);
                const uint32_t b_hi = ((u0 >> (sh_v + 4)) & 0x0Fu) | (((u1 >> (sh_v + 4)) & 0x0Fu) << 4);
                lo |= b_lo << (8 * j);
                hi |= b_hi << (8 * j);
            }
            *reinterpret_cast<uint2 *>(dst + 512 + vk * 128 + vc * 8) = make_uint2(lo, hi);
        }
        __syncthreads();
    }
}

static __global__ void __launch_bounds__(128) qsa_clock_verify_misses(ggml_cuda_qsa_clock_map m) {
    const uint32_t n_miss = m.ctl[2];
    const int head = blockIdx.y;
    const size_t head_stride = m.stride / m.heads;

    for (uint32_t idx = blockIdx.x; idx < n_miss; idx += gridDim.x) {
        const int page = m.miss_page[idx];
        const int slot = m.miss_slot[idx];
        const int record = page / (m.group / 4);
        const int first = (page % (m.group / 4)) * 4;
        const char * src = m.host + size_t(record) * m.stride + size_t(head) * head_stride;
        const unsigned char * dst = reinterpret_cast<const unsigned char *>(
            m.card + (size_t(slot) * m.heads + head) * GGML_QSA_PAGE_HEAD_BYTES);

        for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
            const bool is_v = i >= 512;
            const int j = i % 512;
            const int token = first + j / 128;
            const int d = 2 * (j % 128);
            const uint32_t b0 = ggml_sj_kvarn::code_bit(token, d, is_v, 256, 128, 4);
            const uint32_t b1 = ggml_sj_kvarn::code_bit(token, d + 1, is_v, 256, 128, 4);
            const auto * payload = reinterpret_cast<const uint32_t *>(src + (is_v ? 16384 : 0));
            const unsigned char exp = (unsigned char) (
                ((payload[b0 / 32] >> (b0 % 32)) & 15u) |
                (((payload[b1 / 32] >> (b1 % 32)) & 15u) << 4));
            if (dst[i] != exp) {
                printf("QSA CLOCK FAST MISMATCH payload page=%d slot=%d head=%d i=%d got=%02x exp=%02x\n",
                       page, slot, head, i, (unsigned) dst[i], (unsigned) exp);
                __trap();
            }
        }
        for (int i = threadIdx.x; i < 12; i += blockDim.x) {
            const int offset = i < 4 ? 33792 : i < 8 ? 34560 : 34816;
            const uint16_t exp = reinterpret_cast<const uint16_t *>(src + offset)[first + i % 4];
            const uint16_t got = reinterpret_cast<const uint16_t *>(dst + 1024)[i];
            if (got != exp) {
                printf("QSA CLOCK FAST MISMATCH scale page=%d slot=%d head=%d i=%d got=%04x exp=%04x\n",
                       page, slot, head, i, (unsigned) got, (unsigned) exp);
                __trap();
            }
        }
    }
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_qsa_clock_fast_prepare(
        const ggml_cuda_qsa_clock_map & m,
        const int32_t * desc,
        const int32_t * ids,
        size_t          ids_pitch,
        int             width,
        int             queries,
        const char *    mask,
        size_t          mask_pitch,
        int             mask_n,
        int             mask_kind,
        cudaStream_t    stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(m);
    GGML_UNUSED(desc);
    GGML_UNUSED(ids);
    GGML_UNUSED(ids_pitch);
    GGML_UNUSED(width);
    GGML_UNUSED(queries);
    GGML_UNUSED(mask);
    GGML_UNUSED(mask_pitch);
    GGML_UNUSED(mask_n);
    GGML_UNUSED(mask_kind);
    GGML_UNUSED(stream);
    return false;
#else
    const int mode = ggml_cuda_qsa_clock_fast_mode();
    if (mode <= 0) {
        return false;
    }
    if (m.cells != GGML_QSA_PAGE_CELLS || m.group != 128u ||
        m.slots == 0u || m.records == 0u || m.heads == 0u || m.strip_master != nullptr) {
        return false;
    }
    if ((m.stride % m.heads) != 0u) {
        return false;
    }
    const size_t head_bytes = m.stride / m.heads;
    if ((m.stride & 15u) != 0u || (head_bytes & 15u) != 0u || head_bytes < 35072u) {
        return false;
    }
    if ((((uintptr_t) m.host) & 15u) != 0u || (((uintptr_t) m.card) & 7u) != 0u) {
        return false;
    }
    if (width <= 0 || queries <= 0) {
        return false;
    }

    const uint32_t grid_x = std::min<uint32_t>(256u, m.slots);
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[QSA-CLOCK-FAST] engaged (mode=%d, slots=%u, records=%u, heads=%u, grid_x=%u)\n",
                      mode, m.slots, m.records, m.heads, grid_x);
    }

    qsa_clock_resolve_fast<<<1, 1024, 0, stream>>>(
        m, desc, ids, ids_pitch, width, queries, mask, mask_pitch, mask_n, mask_kind);
    CUDA_CHECK(cudaGetLastError());

    qsa_clock_copy_misses_fast<<<dim3(grid_x, m.heads), 128, 0, stream>>>(m);
    CUDA_CHECK(cudaGetLastError());

    if (mode == 2) {
        qsa_clock_verify_misses<<<dim3(grid_x, m.heads), 128, 0, stream>>>(m);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
#endif
}
