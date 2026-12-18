#include "allreduce-tag3.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "allreduce-fuse.cuh"
#include "convert.cuh"

#include <cuda_bf16.h>

static __device__ __forceinline__ uint64_t ggml_cuda_ar_tag3_pack(float a, float b, float c, uint16_t tag16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const uint64_t h0 = static_cast<uint64_t>(__bfloat16_as_ushort(__float2bfloat16(a)));
    const uint64_t h1 = static_cast<uint64_t>(__bfloat16_as_ushort(__float2bfloat16(b)));
    const uint64_t h2 = static_cast<uint64_t>(__bfloat16_as_ushort(__float2bfloat16(c)));
    return h0 | (h1 << 16) | (h2 << 32) | (static_cast<uint64_t>(tag16) << 48);
#else
    GGML_UNUSED_VARS(a, b, c, tag16);
    NO_DEVICE_CODE;
    return 0ull;
#endif
}

static __device__ __forceinline__ float ggml_cuda_ar_tag3_unpack_f32(uint64_t w, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const unsigned short bits = static_cast<unsigned short>((w >> (lane * 16)) & 0xffffull);
    return __bfloat162float(__ushort_as_bfloat16(bits));
#else
    GGML_UNUSED_VARS(w, lane);
    NO_DEVICE_CODE;
    return 0.0f;
#endif
}

static __device__ __forceinline__ nv_bfloat16 ggml_cuda_ar_tag3_unpack_bf16(uint64_t w, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const unsigned short bits = static_cast<unsigned short>((w >> (lane * 16)) & 0xffffull);
    return __ushort_as_bfloat16(bits);
#else
    GGML_UNUSED_VARS(w, lane);
    NO_DEVICE_CODE;
    return ggml_cuda_cast<nv_bfloat16>(0.0f);
#endif
}

static __device__ __forceinline__ float ggml_cuda_ar_tag3_bf16_round(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return __bfloat162float(__float2bfloat16(x));
#else
    GGML_UNUSED(x);
    NO_DEVICE_CODE;
    return 0.0f;
#endif
}

// Capture-safe 2-GPU 3xBF16+16b-tag one-way push AllReduce (sm_80+).
// Each block bid owns striped 6-element pairs (gtid += gnt); gtid == 0 owns the
// 0..2 tail words when count % 6 != 0. Both GPUs launch identical geometry
// (GGML_CUDA_AR_TAG3_BLOCKS x GGML_CUDA_AR_TAG3_THREADS) so per-(slot, bid)
// counters stay in exact lockstep across eager calls and CUDA graph replays.
template <bool P2P_SPIN>
static __global__ void __launch_bounds__(GGML_CUDA_AR_TAG3_THREADS) ggml_cuda_ar_tag3_bf16_kernel(
        const float    * sendbuf,
        float          * recvbuf,
        uint64_t       * __restrict__ stage_out,
        const uint64_t * __restrict__ stage_in,
        const int        count,
        uint32_t       * __restrict__ dev_counter_mine,
        const uint64_t   timeout_ns,
        uint32_t       * err_mine) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int tid  = threadIdx.x;
    const int bid  = blockIdx.x;
    const int gtid = bid * blockDim.x + tid;
    const int gnt  = gridDim.x * blockDim.x;

    __shared__ uint16_t     s_tag16;
    __shared__ volatile int s_timed_out;
    if (tid == 0) {
        uint32_t c = dev_counter_mine[bid] + 1u;
        if (c > 65535u) {
            c = 1u;
        }
        dev_counter_mine[bid] = c;
        s_tag16     = static_cast<uint16_t>(c);
        s_timed_out = 0;
    }
    __syncthreads();

    const uint64_t tag_shifted = static_cast<uint64_t>(s_tag16) << 48;
    const uint64_t tag_mask    = 0xffff000000000000ull;
    const int      n_words     = (count + 2) / 3;
    const int      n_full_pair = count / 6;

    // Phase 1: push all own pairs as coalesced 16-byte (v2.u64) tagged writes.
    for (int i = gtid; i < n_full_pair; i += gnt) {
        const int base = 6 * i;
        const uint64_t w0 = ggml_cuda_ar_tag3_pack(sendbuf[base + 0], sendbuf[base + 1], sendbuf[base + 2], s_tag16);
        const uint64_t w1 = ggml_cuda_ar_tag3_pack(sendbuf[base + 3], sendbuf[base + 4], sendbuf[base + 5], s_tag16);
        asm volatile("st.volatile.global.v2.u64 [%0], {%1, %2};"
                     :: "l"(stage_out + 2 * i), "l"(w0), "l"(w1) : "memory");
    }
    const bool tail_owner = (gtid == 0);
    if (tail_owner) {
        for (int k = 2 * n_full_pair; k < n_words; ++k) {
            const int e = 3 * k;
            const float a = sendbuf[e];
            const float b = (e + 1 < count) ? sendbuf[e + 1] : 0.0f;
            const float c = (e + 2 < count) ? sendbuf[e + 2] : 0.0f;
            const uint64_t w = ggml_cuda_ar_tag3_pack(a, b, c, s_tag16);
            asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(stage_out + k), "l"(w) : "memory");
        }
    }

    // Phase 2+3: poll own peer words directly (zero arrival RTT or system fence)
    // and reduce bit-identically to stock BF16 wire via ggml_cuda_ar_fadd_rn.
    const uint64_t t0 = timeout_ns != 0 ? ggml_cuda_ar_wall_ns() : 0;
    for (int i = gtid; i < n_full_pair; i += gnt) {
        uint64_t w0 = 0, w1 = 0;
        int spins = 0;
        for (;;) {
            asm volatile("ld.volatile.global.v2.u64 {%0, %1}, [%2];"
                         : "=l"(w0), "=l"(w1) : "l"(stage_in + 2 * i) : "memory");
            if ((w0 & tag_mask) == tag_shifted && (w1 & tag_mask) == tag_shifted) {
                break;
            }
            if (s_timed_out || ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, GGML_CUDA_AR_ERR_LOCKSTEP)) {
                s_timed_out = 1;
                return;
            }
            if constexpr (P2P_SPIN) {
                // Local VRAM poll (zero PCIe traffic): tight-spin first 128 polls to cut wake latency.
                if (spins >= 128) {
                    __nanosleep(spins < 256 ? 32u : 128u);
                }
            } else {
                __nanosleep(64);
            }
            if (spins < 512) {
                ++spins;
            }
        }
        const int base = 6 * i;
        recvbuf[base + 0] = ggml_cuda_ar_fadd_rn(ggml_cuda_ar_tag3_bf16_round(sendbuf[base + 0]), ggml_cuda_ar_tag3_unpack_f32(w0, 0));
        recvbuf[base + 1] = ggml_cuda_ar_fadd_rn(ggml_cuda_ar_tag3_bf16_round(sendbuf[base + 1]), ggml_cuda_ar_tag3_unpack_f32(w0, 1));
        recvbuf[base + 2] = ggml_cuda_ar_fadd_rn(ggml_cuda_ar_tag3_bf16_round(sendbuf[base + 2]), ggml_cuda_ar_tag3_unpack_f32(w0, 2));
        recvbuf[base + 3] = ggml_cuda_ar_fadd_rn(ggml_cuda_ar_tag3_bf16_round(sendbuf[base + 3]), ggml_cuda_ar_tag3_unpack_f32(w1, 0));
        recvbuf[base + 4] = ggml_cuda_ar_fadd_rn(ggml_cuda_ar_tag3_bf16_round(sendbuf[base + 4]), ggml_cuda_ar_tag3_unpack_f32(w1, 1));
        recvbuf[base + 5] = ggml_cuda_ar_fadd_rn(ggml_cuda_ar_tag3_bf16_round(sendbuf[base + 5]), ggml_cuda_ar_tag3_unpack_f32(w1, 2));
    }
    if (tail_owner) {
        for (int k = 2 * n_full_pair; k < n_words; ++k) {
            uint64_t w = 0;
            int spins = 0;
            for (;;) {
                asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(w) : "l"(stage_in + k) : "memory");
                if ((w & tag_mask) == tag_shifted) {
                    break;
                }
                if (s_timed_out || ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, GGML_CUDA_AR_ERR_LOCKSTEP)) {
                    s_timed_out = 1;
                    return;
                }
                if constexpr (P2P_SPIN) {
                    if (spins >= 128) {
                        __nanosleep(spins < 256 ? 32u : 128u);
                    }
                } else {
                    __nanosleep(64);
                }
                if (spins < 512) {
                    ++spins;
                }
            }
            const int e = 3 * k;
            recvbuf[e] = ggml_cuda_ar_fadd_rn(ggml_cuda_ar_tag3_bf16_round(sendbuf[e]), ggml_cuda_ar_tag3_unpack_f32(w, 0));
            if (e + 1 < count) {
                recvbuf[e + 1] = ggml_cuda_ar_fadd_rn(ggml_cuda_ar_tag3_bf16_round(sendbuf[e + 1]), ggml_cuda_ar_tag3_unpack_f32(w, 1));
            }
            if (e + 2 < count) {
                recvbuf[e + 2] = ggml_cuda_ar_fadd_rn(ggml_cuda_ar_tag3_bf16_round(sendbuf[e + 2]), ggml_cuda_ar_tag3_unpack_f32(w, 2));
            }
        }
    }
#else
    GGML_UNUSED_VARS(sendbuf, recvbuf, stage_out, stage_in, count, dev_counter_mine, timeout_ns, err_mine);
    NO_DEVICE_CODE;
#endif
}

// Capture-safe 2-GPU 3xBF16+16b-tag one-way push Fused AllReduce + Residual ADD + RMSNorm * gamma.
// Each CTA (row = blockIdx.x) owns a disjoint staging region of GGML_CUDA_AR_TAG3_FN_ROW_WORDS u64s
// and its own per-(slot, row) counter. Pushes tagged 16-byte word pairs, immediately polls peer
// words into shared memory s_peer[] with zero arrival flag or system fence, then runs the exact
// scalar rms_norm_f32<block_size, 1, false> reduction order for bit-exact parity.
template <int block_size, bool sandwich, bool P2P_SPIN>
static __global__ void __launch_bounds__(block_size) ggml_cuda_ar_fuse_norm_tag3_kernel(
        const float    *                p_own,
        const float    *                x_res,
        float          *                res_dst,
        const float    * __restrict__   gamma,
        float          *                norm_dst,
        uint64_t       * __restrict__   stage_out,
        const uint64_t * __restrict__   stage_in,
        const int                       ncols,
        const float                     eps,
        uint32_t       * __restrict__   dev_counter_mine,
        const uint64_t                  timeout_ns,
        uint32_t       *                err_mine,
        const ggml_cuda_ar_sandwich_args sw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int tid = threadIdx.x;
    const int row = blockIdx.x;

    extern __shared__ uint4 s_peer_raw[];
    nv_bfloat16 * s_peer = reinterpret_cast<nv_bfloat16 *>(s_peer_raw);
    __shared__ float        s_sum[32];
    __shared__ uint16_t     s_tag16;
    __shared__ volatile int s_timed_out;

    if (tid == 0) {
        uint32_t c = dev_counter_mine[row] + 1u;
        if (c > 65535u) {
            c = 1u;
        }
        dev_counter_mine[row] = c;
        s_tag16     = static_cast<uint16_t>(c);
        s_timed_out = 0;
    }
    __syncthreads();

    const int64_t    row_off  = static_cast<int64_t>(row) * ncols;
    const size_t     wire_off = static_cast<size_t>(row) * GGML_CUDA_AR_TAG3_FN_ROW_WORDS;
    const float    * p_row    = p_own    + row_off;
    const float    * x_row    = x_res    + row_off;
    float          * r_row    = res_dst  + row_off;
    float          * n_row    = norm_dst + row_off;
    uint64_t       * row_out  = stage_out + wire_off;
    const uint64_t * row_in   = stage_in  + wire_off;

    const uint64_t tag_shifted = static_cast<uint64_t>(s_tag16) << 48;
    const uint64_t tag_mask    = 0xffff000000000000ull;
    const int      n_words     = (ncols + 2) / 3;
    const int      n_full_pair = ncols / 6;

    // Step 1: push this row's FP32 partial as 3xBF16+16b-tag 16-byte word pairs.
    for (int i = tid; i < n_full_pair; i += block_size) {
        const int base = 6 * i;
        const uint64_t w0 = ggml_cuda_ar_tag3_pack(p_row[base + 0], p_row[base + 1], p_row[base + 2], s_tag16);
        const uint64_t w1 = ggml_cuda_ar_tag3_pack(p_row[base + 3], p_row[base + 4], p_row[base + 5], s_tag16);
        asm volatile("st.volatile.global.v2.u64 [%0], {%1, %2};"
                     :: "l"(row_out + 2 * i), "l"(w0), "l"(w1) : "memory");
    }
    if (tid == 0) {
        for (int k = 2 * n_full_pair; k < n_words; ++k) {
            const int e = 3 * k;
            const float a = p_row[e];
            const float b = (e + 1 < ncols) ? p_row[e + 1] : 0.0f;
            const float c = (e + 2 < ncols) ? p_row[e + 2] : 0.0f;
            const uint64_t w = ggml_cuda_ar_tag3_pack(a, b, c, s_tag16);
            asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(row_out + k), "l"(w) : "memory");
        }
    }

    // Step 2: immediately poll peer's tagged words and unpack BF16 into s_peer[].
    // No barrier needed between Step 1 and Step 2; each thread starts polling as
    // soon as its own writes are issued.
    const uint64_t t0 = timeout_ns != 0 ? ggml_cuda_ar_wall_ns() : 0;
    for (int i = tid; i < n_full_pair; i += block_size) {
        uint64_t w0 = 0, w1 = 0;
        int spins = 0;
        for (;;) {
            asm volatile("ld.volatile.global.v2.u64 {%0, %1}, [%2];"
                         : "=l"(w0), "=l"(w1) : "l"(row_in + 2 * i) : "memory");
            if ((w0 & tag_mask) == tag_shifted && (w1 & tag_mask) == tag_shifted) {
                break;
            }
            if (s_timed_out || ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, GGML_CUDA_AR_ERR_LOCKSTEP)) {
                s_timed_out = 1;
                break;
            }
            if constexpr (P2P_SPIN) {
                if (spins >= 128) {
                    __nanosleep(spins < 256 ? 32u : 128u);
                }
            } else {
                __nanosleep(64);
            }
            if (spins < 512) {
                ++spins;
            }
        }
        if (s_timed_out) {
            break;
        }
        const int base = 6 * i;
        s_peer[base + 0] = ggml_cuda_ar_tag3_unpack_bf16(w0, 0);
        s_peer[base + 1] = ggml_cuda_ar_tag3_unpack_bf16(w0, 1);
        s_peer[base + 2] = ggml_cuda_ar_tag3_unpack_bf16(w0, 2);
        s_peer[base + 3] = ggml_cuda_ar_tag3_unpack_bf16(w1, 0);
        s_peer[base + 4] = ggml_cuda_ar_tag3_unpack_bf16(w1, 1);
        s_peer[base + 5] = ggml_cuda_ar_tag3_unpack_bf16(w1, 2);
    }
    if (tid == 0 && !s_timed_out) {
        for (int k = 2 * n_full_pair; k < n_words; ++k) {
            uint64_t w = 0;
            int spins = 0;
            for (;;) {
                asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(w) : "l"(row_in + k) : "memory");
                if ((w & tag_mask) == tag_shifted) {
                    break;
                }
                if (s_timed_out || ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, GGML_CUDA_AR_ERR_LOCKSTEP)) {
                    s_timed_out = 1;
                    break;
                }
                if constexpr (P2P_SPIN) {
                    if (spins >= 128) {
                        __nanosleep(spins < 256 ? 32u : 128u);
                    }
                } else {
                    __nanosleep(64);
                }
                if (spins < 512) {
                    ++spins;
                }
            }
            if (s_timed_out) {
                break;
            }
            const int e = 3 * k;
            s_peer[e] = ggml_cuda_ar_tag3_unpack_bf16(w, 0);
            if (e + 1 < ncols) { s_peer[e + 1] = ggml_cuda_ar_tag3_unpack_bf16(w, 1); }
            if (e + 2 < ncols) { s_peer[e + 2] = ggml_cuda_ar_tag3_unpack_bf16(w, 2); }
        }
    }

    // Ensure all Step 1 reads of p_row and all Step 2 writes to s_peer[] finish
    // before Step 3 reads s_peer[] and writes r_row (safe for r_row == p_row or x_row).
    __syncthreads();
    if (s_timed_out) {
        return;
    }

    if constexpr (sandwich) {
        const auto ar_sum = [&](const int col) {
            return ggml_cuda_ar_fadd_rn(
                ggml_cuda_ar_tag3_bf16_round(p_row[col]),
                __bfloat162float(s_peer[col]));
        };
        ggml_cuda_ar_sandwich_epilogue<block_size>(ar_sum, x_row, r_row, n_row, gamma, sw, ncols, eps, s_sum);
        return;
    }

    // Step 3: deterministic BF16-wire sum + residual ADD + exact scalar rms_norm_f32 accumulation.
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float ar_sum = ggml_cuda_ar_fadd_rn(
            ggml_cuda_ar_tag3_bf16_round(p_row[col]),
            __bfloat162float(s_peer[col]));
        const float xi = ggml_cuda_ar_fadd_rn(x_row[col], ar_sum);
        r_row[col] = xi;
        tmp += xi * xi;
    }

    // block_reduce includes __syncthreads(), guaranteeing all Step 3 reads of p_row/x_row
    // complete before Step 4 writes n_row (safe for n_row == p_row or x_row).
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    // Step 4: write normalized output n_row = scale * r_row * gamma.
    for (int col = tid; col < ncols; col += block_size) {
        n_row[col] = scale * r_row[col] * gamma[col];
    }
#else
    GGML_UNUSED_VARS(p_own, x_res, res_dst, gamma, norm_dst, stage_out, stage_in,
                     ncols, eps, dev_counter_mine, timeout_ns, err_mine, sw);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_ar_tag3_bf16_launch(
        const float    * sendbuf,
        float          * recvbuf,
        uint64_t       * stage_out,
        const uint64_t * stage_in,
        int              count,
        uint32_t       * dev_counter_mine,
        uint64_t         timeout_ns,
        uint32_t       * err_mine,
        cudaStream_t     stream,
        bool             is_p2p) {
    GGML_ASSERT(count > 0 && static_cast<size_t>(count) <= GGML_CUDA_AR_TAG3_MAX_CHUNK_ELEMS);
    if (is_p2p) {
        ggml_cuda_ar_tag3_bf16_kernel<true><<<dim3(GGML_CUDA_AR_TAG3_BLOCKS), dim3(GGML_CUDA_AR_TAG3_THREADS), 0, stream>>>(
            sendbuf, recvbuf, stage_out, stage_in, count, dev_counter_mine, timeout_ns, err_mine);
    } else {
        ggml_cuda_ar_tag3_bf16_kernel<false><<<dim3(GGML_CUDA_AR_TAG3_BLOCKS), dim3(GGML_CUDA_AR_TAG3_THREADS), 0, stream>>>(
            sendbuf, recvbuf, stage_out, stage_in, count, dev_counter_mine, timeout_ns, err_mine);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_ar_fuse_norm_tag3_launch(
        const float    * p_own,
        const float    * x_res,
        float          * res_dst,
        const float    * gamma,
        float          * norm_dst,
        uint64_t       * stage_out,
        const uint64_t * stage_in,
        int              ncols,
        int              nrows,
        float            eps,
        uint32_t       * dev_counter_mine,
        uint64_t         timeout_ns,
        uint32_t       * err_mine,
        cudaStream_t     stream,
        const ggml_cuda_ar_sandwich_args * sw,
        bool             is_p2p) {
    GGML_ASSERT(ncols > 0 && ncols <= GGML_CUDA_AR_FUSE_NORM_MAX_COLS);
    GGML_ASSERT(nrows > 0 && nrows <= GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS);

    const size_t smem_bytes = ggml_cuda_ar_fuse_norm_row_stride(ncols) * sizeof(nv_bfloat16);
    const ggml_cuda_ar_sandwich_args sw_val = sw != nullptr ? *sw : ggml_cuda_ar_sandwich_args{};
#define GGML_CUDA_AR_FN_TAG3_LAUNCH(BS, SW, P2P)                                                     \
    ggml_cuda_ar_fuse_norm_tag3_kernel<BS, SW, P2P><<<dim3(nrows), dim3(BS), smem_bytes, stream>>>( \
        p_own, x_res, res_dst, gamma, norm_dst, stage_out, stage_in,                                 \
        ncols, eps, dev_counter_mine, timeout_ns, err_mine, sw_val)
    if (ncols < 1024) {
        if (sw != nullptr) {
            if (is_p2p) { GGML_CUDA_AR_FN_TAG3_LAUNCH(256, true, true); } else { GGML_CUDA_AR_FN_TAG3_LAUNCH(256, true, false); }
        } else {
            if (is_p2p) { GGML_CUDA_AR_FN_TAG3_LAUNCH(256, false, true); } else { GGML_CUDA_AR_FN_TAG3_LAUNCH(256, false, false); }
        }
    } else {
        if (sw != nullptr) {
            if (is_p2p) { GGML_CUDA_AR_FN_TAG3_LAUNCH(1024, true, true); } else { GGML_CUDA_AR_FN_TAG3_LAUNCH(1024, true, false); }
        } else {
            if (is_p2p) { GGML_CUDA_AR_FN_TAG3_LAUNCH(1024, false, true); } else { GGML_CUDA_AR_FN_TAG3_LAUNCH(1024, false, false); }
        }
    }
#undef GGML_CUDA_AR_FN_TAG3_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}

#else // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

void ggml_cuda_ar_tag3_bf16_launch(
        const float *, float *, uint64_t *, const uint64_t *, int,
        uint32_t *, uint64_t, uint32_t *, cudaStream_t, bool) {
    GGML_ABORT("allreduce-tag3: unsupported on HIP/MUSA");
}

void ggml_cuda_ar_fuse_norm_tag3_launch(
        const float *, const float *, float *, const float *, float *,
        uint64_t *, const uint64_t *, int, int, float,
        uint32_t *, uint64_t, uint32_t *, cudaStream_t, const ggml_cuda_ar_sandwich_args *, bool) {
    GGML_ABORT("allreduce-tag3: unsupported on HIP/MUSA");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
