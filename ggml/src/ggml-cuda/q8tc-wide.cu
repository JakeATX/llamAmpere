// MUSPEED Q8TC-W32: dense Q8_0 at T = 9..32 columns (multi-user draft verify: 2 users x 5 rows = 10, 4 x 5 = 20) on f16
// tensor cores in ONE launch: every 16-row weight tile is staged and converted once and feeds ceil(T/8) mma column tiles.
// GGML_CUDA_Q8TC_W32=1 (default off). Without it the T > 8 products run mul_mat_q over q8_1 activations (plus the
// stream-k fixup and the quantize kernel), or with GGML_CUDA_Q8TC_MU=1 as ceil(T/8) separate Q8TC launches that each read
// the whole weight matrix again.
// Arithmetic per output column is the one of k_q8tc3<NW, HILO, MINB, IA = false, PIPE = false> (q8tc-kern.cuh) on an
// 8-column slice holding that column: the same weight fragments, the same f16 rounding of the activation (HILO: the same
// residual), the same mma per k step, the same per-block scale and accumulation order, the same fixed-order warp
// reduction. An mma output element depends only on its own column of B, so column c of a T-column launch equals column
// c of the k_q8tc3 launch of its slice: bit-exact against the GGML_CUDA_Q8TC_MU slicing and per-user T <= 8 runs when
// those take k_q8tc3 (GGML_CUDA_Q8TC_DB and the Q8TC split-K off, as by default; the same per-tensor mode, plain launch).
#include "q8tc-wide.cuh"
#include "q8tc.cuh"

#include <atomic>
#include <cstdlib>

bool ggml_cuda_q8tc_w32_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_Q8TC_W32"); return e && atoi(e) == 1; }();
    return on;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "q8tc-kern.cuh"

// NT column tiles of 8 (T <= 8*NT). Single-stage staging (no PIPE), IA off: the k_q8tc3 default instantiations.
template <int NW, bool HILO, int MINB, int NT>
static __global__ void __launch_bounds__(32*NW, MINB) k_q8tc3w(const q8a16_args a, const int nb, const int T) {
#ifdef AMPERE_MMA_AVAILABLE
    extern __shared__ __align__(16) uint32_t sw3[];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    int k = 0;
    while (k < a.n - 1 && blockIdx.x >= a.blk_end[k]) {
        ++k;
    }
    const int tile = blockIdx.x - (k == 0 ? 0 : a.blk_end[k - 1]);
    const int nr = a.nrows[k];
    const char * vx = a.vx[k] + (int64_t) tile*16*a.srow[k];
    const int64_t srow = a.srow[k];
    const int rmax = nr - 1 - tile*16;
    const int nch = nb/8;
    bool colok[NT];
    const float * xc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        colok[t] = 8*t + gid < T;
        xc[t] = a.x[k] + (int64_t) (colok[t] ? 8*t + gid : 0)*a.sx[k] + 4*tig;
    }
    uint32_t * S = sw3 + w*16*68;

    float acc[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
    }
    for (int ch = w; ch < nch; ch += NW) {
#pragma unroll
        for (int i0 = 0; i0 < 9; ++i0) {
            const int i = i0*32 + lane;
            if (i < 16*17) {
                const int r = i / 17, c = i - r*17;
                const uint32_t sa = (uint32_t) __cvta_generic_to_shared(&S[r*68 + c*4]);
                const char * g = vx + (int64_t) min(r, rmax)*srow + (int64_t) ch*Q8TC_CHUNK_BYTES + c*16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(g));
            }
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;");
        __syncwarp();
        const uint32_t * S0 = S + gid*68;
        const uint32_t * S1 = S + (gid + 8)*68;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t * W0 = S0 + 17*j;
            const uint32_t * W1 = S1 + 17*j;
            uint32_t q0[2][2], q1[2][2];   // [block even/odd][word tig / tig + 4]
            q0[0][0] = __byte_perm(W0[tig], W0[tig + 1], 0x5432); q0[0][1] = __byte_perm(W0[tig + 4], W0[tig + 5], 0x5432);
            q1[0][0] = __byte_perm(W1[tig], W1[tig + 1], 0x5432); q1[0][1] = __byte_perm(W1[tig + 4], W1[tig + 5], 0x5432);
            q0[1][0] = W0[9 + tig]; q0[1][1] = W0[13 + tig];
            q1[1][0] = W1[9 + tig]; q1[1][1] = W1[13 + tig];
            const float dw0[2] = { __half2float(((const half *) W0)[0]), __half2float(((const half *) W0)[17]) };
            const float dw1[2] = { __half2float(((const half *) W1)[0]), __half2float(((const half *) W1)[17]) };
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float4 xv[NT][2];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float * xb = xc[t] + (8*ch + 2*j + e)*QK8_0;
                    xv[t][0] = colok[t] ? *(const float4 *) xb        : make_float4(0.f, 0.f, 0.f, 0.f);
                    xv[t][1] = colok[t] ? *(const float4 *) (xb + 16) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
                float c[NT][4];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0.0f;
                }
#pragma unroll
                for (int st = 0; st < 2; ++st) {
                    uint32_t a0, a2, a1, a3;
                    q8tc_i8_f16(q0[e][st], a0, a2);
                    q8tc_i8_f16(q1[e][st], a1, a3);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float4 v = xv[t][st];
                        const uint32_t b0 = q8tc_h2(v.x, v.y), b1 = q8tc_h2(v.z, v.w);
                        q8tc_mma16(c[t], a0, a1, a2, a3, b0, b1);
                        if constexpr (HILO) {
                            const half2 h0 = *(const half2 *) &b0, h1 = *(const half2 *) &b1;
                            const uint32_t l0 = q8tc_h2(v.x - __low2float(h0), v.y - __high2float(h0));
                            const uint32_t l1 = q8tc_h2(v.z - __low2float(h1), v.w - __high2float(h1));
                            q8tc_mma16(c[t], a0, a1, a2, a3, l0, l1);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[t][0] += c[t][0]*dw0[e];
                    acc[t][1] += c[t][1]*dw0[e];
                    acc[t][2] += c[t][2]*dw1[e];
                    acc[t][3] += c[t][3]*dw1[e];
                }
            }
        }
        __syncwarp();
    }

    if constexpr (NW > 1) {
        __syncthreads();
        float * red = (float *) sw3;   // [NW][32][4*NT] floats <= NW*16*68 words (NT <= 4)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                red[(w*32 + lane)*4*NT + 4*t + i] = acc[t][i];
            }
        }
        __syncthreads();
        if (w > 0) {
            return;
        }
        for (int v = 1; v < NW; ++v) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[t][i] += red[(v*32 + lane)*4*NT + 4*t + i];
                }
            }
        }
    }
    float * dst = a.dst[k];
    const int64_t sd = a.sd[k];
    const int r0 = tile*16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int c0 = 8*t + 2*tig, c1 = c0 + 1;
        if (r0 < nr) {
            if (c0 < T) { dst[c0*sd + r0] = acc[t][0]; }
            if (c1 < T) { dst[c1*sd + r0] = acc[t][1]; }
        }
        if (r1 < nr) {
            if (c0 < T) { dst[c0*sd + r1] = acc[t][2]; }
            if (c1 < T) { dst[c1*sd + r1] = acc[t][3]; }
        }
    }
#else
    GGML_UNUSED_VARS(a, nb, T);
    NO_DEVICE_CODE;
#endif
}

template <int NW, bool HILO, int MINB>
static void q8tc_w_launch(const q8a16_args & a, const int T, const int nb, cudaStream_t st) {
    const size_t sm = NW*16*68*sizeof(uint32_t);
    const dim3 grid(a.blk_end[a.n - 1]);
    switch ((T + 7)/8) {
        case 2: k_q8tc3w<NW, HILO, MINB, 2><<<grid, 32*NW, sm, st>>>(a, nb, T); break;
        case 3: k_q8tc3w<NW, HILO, MINB, 3><<<grid, 32*NW, sm, st>>>(a, nb, T); break;
        case 4: k_q8tc3w<NW, HILO, MINB, 4><<<grid, 32*NW, sm, st>>>(a, nb, T); break;
        default: GGML_ABORT("q8tc w32: width");
    }
}

bool ggml_cuda_q8tc_w32_try(ggml_backend_cuda_context & ctx, q8a16_args & a, const int T, const int nb, const ggml_tensor * w,
        const bool group) {
    if (!ggml_cuda_q8tc_w32_on() || T < 9 || T > 32 || ggml_cuda_q8tc_ia() || ggml_cuda_q8tc_pipe()) {
        return false;
    }
    // the Q8TC member / alignment / mode checks at an 8-column width (prep refuses T > 8 only through its width check);
    // fills a.blk_end and returns this member set's mode (0 = refused, nothing launched)
    const int mode = ggml_cuda_q8tc_prep(ctx, a, 8, nb, w, group);
    if (mode == 0) {
        return false;
    }
    cudaStream_t st = ctx.stream();
    const bool few = nb/8 <= 9;   // the k_q8tc3 tiling: K <= 2304 -> 3 warps, 4 CTAs/SM; else 6 warps, 2 CTAs/SM
    if (mode == 1) {
        few ? q8tc_w_launch<3, false, 4>(a, T, nb, st) : q8tc_w_launch<6, false, 2>(a, T, nb, st);
    } else {
        few ? q8tc_w_launch<3, true, 4>(a, T, nb, st) : q8tc_w_launch<6, true, 2>(a, T, nb, st);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[Q8TC-W32] engaged (first: %s, group=%d, mode=%d, T=%d, n=%d, nb=%d)\n", w ? w->name : "?", (int) group,
                mode, T, a.n, nb);
    }
    return true;
}

#else

bool ggml_cuda_q8tc_w32_try(ggml_backend_cuda_context &, q8a16_args &, int, int, const ggml_tensor *, bool) { return false; }

#endif
