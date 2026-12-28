#pragma once
// Kernel of amp-act.cu (also built by the lane's microbench).
#include "amp-mv.cuh"
#include "amp-pf.cuh"

// Quantize four values and store them in layout fmt: i counts groups of four in the row of K values, eight neighbouring lanes hold one
// 32-value group. ok: this lane has values; every lane of the warp calls this.
template <int fmt>
static __device__ __forceinline__ void amp_act_store(const float4 & v, const int i, const bool ok, char * act, const int K) {
    if constexpr (fmt == GGML_CUDA_AMP_FMT_F32) {
        if (ok) {
            ((float4 *) act)[i] = v;
        }
        return;
    }
    const int  b  = i / 8;  // 32-value group
    const int  l  = i % 8;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_reduce_max<8>(amax);
    const float d = amax / 127.0f;
    const int q0 = amax == 0.0f ? 0 : (int) roundf(v.x / d);
    const int q1 = amax == 0.0f ? 0 : (int) roundf(v.y / d);
    const int q2 = amax == 0.0f ? 0 : (int) roundf(v.z / d);
    const int q3 = amax == 0.0f ? 0 : (int) roundf(v.w / d);
    const uint32_t q = (uint32_t) (q0 & 0xff) | ((uint32_t) (q1 & 0xff) << 8) | ((uint32_t) (q2 & 0xff) << 16) | ((uint32_t) (q3 & 0xff) << 24);
    if constexpr (fmt == GGML_CUDA_AMP_FMT_K64) {
        // float on purpose: the int warp_reduce_sum adds all 32 lanes on Ampere, whatever its width
        const float qs = warp_reduce_sum<8>((float) (q0 + q1 + q2 + q3));
        if (ok) {
            ((uint32_t *) act)[(b/2)*16 + (l/2)*4 + (b & 1)*2 + (l & 1)] = q;
            if (l == 0) {
                float * f = (float *) (act + K) + (b/2)*4 + (b & 1);
                f[0] = d;
                f[2] = 0.5f*d*qs;
            }
        }
    } else if constexpr (fmt == GGML_CUDA_AMP_FMT_K128) {
        const int s4 = q0 + q1 + q2 + q3;
        const int s8 = s4 + __shfl_xor_sync(0xffffffffu, s4, 1);
        if (ok) {
            const int g = b & 7;                       // 32-value group in the block
            const int t = (g & 4) + (l >> 1);          // lane
            const int f = g & 3;
            char * tail = act + K + (b >> 3)*96;
            ((uint32_t *) act)[(b >> 3)*64 + 8*t + 2*f + (l & 1)] = q;
            if ((l & 1) == 0) {
                ((int16_t *) (tail + 32))[4*t + f] = (int16_t) s8;
            }
            if (l == 0) {
                ((float *) tail)[g] = d;
            }
        }
    } else if constexpr (fmt == GGML_CUDA_AMP_FMT_B32) {
        const float qs = warp_reduce_sum<8>((float) (q0 + q1 + q2 + q3));
        if (ok) {
            ((uint32_t *) act)[i] = q;
            if (l == 0) {
                ((float2 *) (act + K))[b] = make_float2(d, __int_as_float((int) qs));
            }
        }
    } else if constexpr (fmt == GGML_CUDA_AMP_FMT_IQ32) {
        if (ok) {
            char * p = act + 32*b + 8*(l & 3) + (l >> 2);
            p[0] = (char) q0;
            p[2] = (char) q1;
            p[4] = (char) q2;
            p[6] = (char) q3;
            if (l == 0) {
                ((float *) (act + K))[b] = d;
            }
        }
    } else if constexpr (fmt == GGML_CUDA_AMP_FMT_N18_LH || fmt == GGML_CUDA_AMP_FMT_N18_IL) {
        const float qs = fmt == GGML_CUDA_AMP_FMT_N18_LH ? warp_reduce_sum<8>((float) (q0 + q1 + q2 + q3)) : 0.0f;
        if (ok) {
            char * win = act + 48*b;
            const int o = ((18*b) & 7) + 2; // the 16 nibble bytes start here in the 24-byte window
            const int h = l >> 2;           // nibble: low = values 0..15, high = 16..31
            if constexpr (fmt == GGML_CUDA_AMP_FMT_N18_LH) {
                uint16_t * p = (uint16_t *) (win + 24*h + o + 4*(l & 3));
                p[0] = (uint16_t) q;
                p[1] = (uint16_t) (q >> 16);
            } else {
                char * p = win + 2*(o + 4*(l & 3)) + h;
                p[0] = (char) q0;
                p[2] = (char) q1;
                p[4] = (char) q2;
                p[6] = (char) q3;
            }
            if ((l & 3) == 0) { // zeros around the values
                constexpr bool lh = fmt == GGML_CUDA_AMP_FMT_N18_LH;
#pragma unroll
                for (int z = 0; z < 24; z += 2) {
                    if (z < o || z >= o + 16) {
                        if constexpr (lh) {
                            *(uint16_t *) (win + 24*h + z) = 0;
                        } else if (h == 0) {
                            *(uint32_t *) (win + 2*z) = 0;
                        }
                    }
                }
            }
            if (l == 0) {
                if constexpr (fmt == GGML_CUDA_AMP_FMT_N18_LH) {
                    ((float2 *) (act + (K/32)*48))[b] = make_float2(d, __int_as_float(GGML_CUDA_AMP_I2F_BIAS - 8*(int) qs));
                } else {
                    ((float *) (act + (K/32)*48))[b] = d;
                }
            }
        }
    } else {
        if (ok) {
            char * win = act + 40*b;
            const int o = ((34*b) & 7) + 2; // the 32 values start here in the window, on 2 bytes
            uint16_t * p = (uint16_t *) (win + o + 4*l);
            p[0] = (uint16_t) q;
            p[1] = (uint16_t) (q >> 16);
            if (l == 0) {
#pragma unroll
                for (int z = 0; z < 8; z += 2) {
                    if (z < o) { *(uint16_t *) (win + z) = 0; }
                }
                ((float *) (act + (K/32)*40))[b] = d;
            }
            if (l == 7) {
#pragma unroll
                for (int z = 34; z < 40; z += 2) {
                    if (z >= o + 32) { *(uint16_t *) (win + z) = 0; }
                }
            }
        }
    }
}

// The part of thread tid of a block of NT in the RMS norm of one row: it holds values 4(tid + r*NT)..+3 in v[r]. dst gets the normed row.
template <int NT, int VPT>
static __device__ __forceinline__ void amp_act_norm(const int tid, const float * x, const float * __restrict__ mul, const float eps, float * dst, const int K, float4 * v) {
    const int n4  = K/4;
    float4 m[VPT];
    float  sum = 0.0f;
#pragma unroll
    for (int r = 0; r < VPT; ++r) {
        const int i = tid + r*NT;
        v[r] = m[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < n4) {
            v[r] = ((const float4 *) x)[i];
            m[r] = ((const float4 *) mul)[i]; // requested with x: one global latency, not two
        }
    }
#pragma unroll
    for (int r = 0; r < VPT; ++r) {
        sum += v[r].x*v[r].x + v[r].y*v[r].y + v[r].z*v[r].z + v[r].w*v[r].w;
    }
    sum = warp_reduce_sum<32>(sum);
    __shared__ float s[NT/32];
    const int warp = tid / 32;
    if (tid % 32 == 0) {
        s[warp] = sum;
    }
    __syncthreads();
    // every warp adds up all warps' sums: NT/32 <= 32 values, one per lane
    sum = tid % 32 < NT/32 ? s[tid % 32] : 0.0f;
    sum = warp_reduce_sum<32>(sum);
    const float scale = rsqrtf(sum / K + eps);
#pragma unroll
    for (int r = 0; r < VPT; ++r) {
        v[r].x = scale*v[r].x*m[r].x;
        v[r].y = scale*v[r].y*m[r].y;
        v[r].z = scale*v[r].z*m[r].z;
        v[r].w = scale*v[r].w*m[r].w;
        const int i = tid + r*NT;
        if (i < n4) {
            ((float4 *) dst)[i] = v[r];
        }
    }
}

// Thread i holds values 4i..4i+3, eight neighbours hold one 32-value group. norm needs the sum over the row, so it runs as
// one block; quantization alone is spread over blocks. The nb blocks of a row are followed by blocks that only prefetch.
template <int NT, int VPT, int fmt, bool norm>
__launch_bounds__(NT, 1)
static __global__ void amp_act_kernel(const float * x, const float * __restrict__ mul, const float eps, float * dst, char * act,
                                      const int K, const size_t act_stride, const int nb, const ggml_cuda_amp_pf pf) {
    const int tid = threadIdx.x;
    if ((int) blockIdx.x >= nb) {
        amp_pf_line(pf, ((blockIdx.x - nb)*gridDim.y + blockIdx.y)*NT + tid);
        return;
    }
    const int i0  = norm ? tid : (int) blockIdx.x*NT + tid;
    const int n4  = K/4;
    // one row per column of the mat-vec
    const size_t rc = blockIdx.y;
    x   += rc*K;
    dst += rc*K;
    act += rc*act_stride;
    float4 v[VPT];
    if constexpr (norm) {
        amp_act_norm<NT, VPT>(tid, x, mul, eps, dst, K, v);
    } else {
#pragma unroll
        for (int r = 0; r < VPT; ++r) {
            const int i = i0 + r*NT;
            v[r] = i < n4 ? ((const float4 *) x)[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
#pragma unroll
        for (int r = 0; r < VPT; ++r) {
            const int i = i0 + r*NT;
            amp_act_store<fmt>(v[r], i, i < n4, act, K);
        }
    }
}
