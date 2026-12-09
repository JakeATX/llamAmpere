// [P35-HCUP] see hc-p35.cuh
#include "hc-p35.cuh"

#include <atomic>
#include <cstdlib>

static constexpr int P35_UP_WARPS = 16;   // embedding columns per CTA (as hcf_up_gate_q8)

bool ggml_cuda_p35_hc_up_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_P35_HC_UP");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static __device__ __forceinline__ uint32_t p35_q8_load_u32(const void * p) {
    const uint16_t * p16 = (const uint16_t *) p;
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

static __device__ __forceinline__ float4 p35_q8_unpack4(uint32_t v, float d) {
    const int8_t q0 = (int8_t) (v >>  0);
    const int8_t q1 = (int8_t) (v >>  8);
    const int8_t q2 = (int8_t) (v >> 16);
    const int8_t q3 = (int8_t) (v >> 24);
    return make_float4(d * (float) q0, d * (float) q1, d * (float) q2, d * (float) q3);
}

// Grid: ceil(n_embd / 16), Block: 512 (16 warps, one embedding column i per warp; lanes 8s..8s+7 own stream s).
template <int NIT>
static __global__ void __launch_bounds__(P35_UP_WARPS*WARP_SIZE, 2)
p35_hc_up_q8_t1(
        const float * __restrict__ x, const float * __restrict__ wn,
        const float * __restrict__ act, const float * __restrict__ r,
        const char * __restrict__ wu, const int64_t su,
        const int n_embd, const float out_scale, float * __restrict__ dst) {
    constexpr int R  = NIT*64;
    constexpr int hc = 4;
    __shared__ float4 act_s[R/4];
    __shared__ float  r_s[hc];

    const int  warp = threadIdx.x / WARP_SIZE;
    const int  lane = threadIdx.x % WARP_SIZE;
    const int  i    = blockIdx.x*P35_UP_WARPS + warp;
    const bool live = i < n_embd;
    const int  s    = lane / 8;
    const int  l8   = lane % 8;
    const int  j    = s*n_embd + i;

    // weight loads first (independent of the staged activations)
    const block_q8_0 * rp = (const block_q8_0 *) (wu + (int64_t) (live ? j : 0)*su) + (l8 >> 2);
    const int q_off = (l8 & 3)*8;
    half     dq[NIT];
    uint32_t q0[NIT];
    uint32_t q1[NIT];
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const block_q8_0 * bp = rp + it*2;
        dq[it] = bp->d;
        q0[it] = p35_q8_load_u32(bp->qs + q_off + 0);
        q1[it] = p35_q8_load_u32(bp->qs + q_off + 4);
    }

    for (int idx = threadIdx.x; idx < R/4; idx += blockDim.x) {
        act_s[idx] = ((const float4 *) act)[idx];
    }
    if (threadIdx.x < hc) {
        r_s[threadIdx.x] = r[threadIdx.x];
    }
    __syncthreads();
    if (!live) {
        return;
    }

    float g = 0.0f;
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const float d = __half2float(dq[it]);
        const int   u = it*8 + l8;
        const float4 wlo = p35_q8_unpack4(q0[it], d);
        const float4 a0  = act_s[2*u + 0];
        g += wlo.x*a0.x + wlo.y*a0.y + wlo.z*a0.z + wlo.w*a0.w;
        const float4 whi = p35_q8_unpack4(q1[it], d);
        const float4 a1  = act_s[2*u + 1];
        g += whi.x*a1.x + whi.y*a1.y + whi.z*a1.z + whi.w*a1.w;
    }

    const float wnj = wn[j];
    g += __shfl_xor_sync(0xFFFFFFFF, g, 4);
    g += __shfl_xor_sync(0xFFFFFFFF, g, 2);
    g += __shfl_xor_sync(0xFFFFFFFF, g, 1);
    const float xnv = (x[j]*r_s[s])*wnj;
    float v = xnv*(1.0f/(1.0f + expf(-g)));
    v += __shfl_xor_sync(0xFFFFFFFF, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFF, v, 16);
    if (lane == 0) {
        dst[i] = out_scale*v;
    }
}

bool ggml_cuda_p35_hc_up_q8(cudaStream_t stream, int T, const float * x, const float * wn, const float * act, const float * r,
        const char * wu, int64_t su, int n_embd, int R, float out_scale, float * dst) {
    if (T != 1 || (R != 256 && R != 512) || (((uintptr_t) act) % 16) != 0) {
        return false;
    }
    const dim3 grid((n_embd + P35_UP_WARPS - 1)/P35_UP_WARPS);
    const dim3 block(P35_UP_WARPS*WARP_SIZE);
    if (R == 256) {
        p35_hc_up_q8_t1<4><<<grid, block, 0, stream>>>(x, wn, act, r, wu, su, n_embd, out_scale, dst);
    } else {
        p35_hc_up_q8_t1<8><<<grid, block, 0, stream>>>(x, wn, act, r, wu, su, n_embd, out_scale, dst);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[P35-HCUP] engaged: decode hc up Q8_0 with preloaded weights (n_embd=%d, R=%d)\n", n_embd, R);
    }
    return true;
}
