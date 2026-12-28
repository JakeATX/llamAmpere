// Q, K and V of one token in one launch when some of the weights are Q8_0, whose products take the activation in F32 (q8a16.cu): they share the launch of amp-qkv.cu with
// weights of one K-quant type, or run without any. Files of the Gemma 4 E family keep K and V in Q8_0 beside a Q4_K or Q5_K Q.
#include "amp-qkv-kernel.cuh"

// Q8_0 with an F32 activation: lane l takes values 8*(l%4) .. of block l/4 of eight. The weights start on any even byte: the two aligned words around them
struct amp_q8_0f {
    static constexpr ggml_type type = GGML_TYPE_Q8_0;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_NONE;
    static constexpr int qk = 32, step = 8, bs = sizeof(block_q8_0);
    struct lane { int q; };
    struct act { float4 a, b; };
    struct hot { uint2 lo, hi; uint32_t d; };

    static __device__ __forceinline__ lane mk_lane(const int i) { return { i & 3 }; }
    static __device__ __forceinline__ int  blk(const int i) { return i >> 2; }
    static __device__ __forceinline__ uint32_t off(const char * b, const lane & L) { return (uint32_t) (((uintptr_t) b + 2 + 8*L.q) & 7); }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        const uint32_t o = off(b, L);
        const char *   p = b + 2 + 8*L.q - o;
        w.lo = __ldg((const uint2 *) p);
        w.hi = __ldg((const uint2 *) (p + (o ? 8 : 0)));
        w.d  = __ldg((const uint16_t *) b);
    }
    static __device__ __forceinline__ act load_act(const char * a, const int, const int k, const lane & L) {
        const float4 * p = (const float4 *) a + 8*k + 2*L.q;
        return { __ldg(p), __ldg(p + 1) };
    }
    static __device__ __forceinline__ float val(const uint32_t u, const uint32_t sel) { return __uint_as_float(__byte_perm(u, 0x4B000000u, sel)) - 8388736.0f; }
    static __device__ __forceinline__ float dot(const hot & w, const act & y, const lane & L, const char * b) {
        const uint32_t o  = off(b, L);
        const uint32_t w0 = o & 4 ? w.lo.y : w.lo.x, w1 = o & 4 ? w.hi.x : w.lo.y, w2 = o & 4 ? w.hi.y : w.hi.x;
        const uint32_t u0 = __funnelshift_r(w0, w1, 8*(o & 3)) ^ 0x80808080u, u1 = __funnelshift_r(w1, w2, 8*(o & 3)) ^ 0x80808080u;
        float p = val(u0, 0x7540)*y.a.x;
        p = fmaf(val(u0, 0x7541), y.a.y, p);
        p = fmaf(val(u0, 0x7542), y.a.z, p);
        p = fmaf(val(u0, 0x7543), y.a.w, p);
        p = fmaf(val(u1, 0x7540), y.b.x, p);
        p = fmaf(val(u1, 0x7541), y.b.y, p);
        p = fmaf(val(u1, 0x7542), y.b.z, p);
        p = fmaf(val(u1, 0x7543), y.b.w, p);
        half h;
        *(uint16_t *) &h = (uint16_t) w.d;
        return __half2float(h)*p;
    }
};

// members [0, n1) of type C on act, the others Q8_0 on x
template <typename C, int P, int NP>
__launch_bounds__(32*P, 1)
static __global__ void amp_qkv_f32_kernel(const amp_qkv_args a, const char * __restrict__ act, const char * __restrict__ x, const int K, const int n1, const size_t row_bytes1, const size_t row_bytes2) {
    if (blockIdx.x < a.m[n1 - 1].blk_end) {
        amp_qkv<C, P, NP>(a, act, K, row_bytes1);
    } else {
        amp_qkv<amp_q8_0f, P, NP>(a, x, K, row_bytes2);
    }
    amp_qkv_prefetch<P>(a);
}

bool ggml_cuda_amp_qkv_f32_first(const ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

void ggml_cuda_amp_qkv_f32_launch(amp_qkv_args & a, const int n1, const ggml_type t1, const char * act, const float * x, const int64_t K, const size_t rb1, const size_t rb2, cudaStream_t stream) {
    constexpr int P = 2, NP = 2;
    const uint32_t blk = amp_qkv_blocks(a, NP);
    amp_qkv_prefetch_from(a, blk, 32*P);
    const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
    const char * xc = (const char *) x;
    if (n1 == 0) {
        ggml_cuda_kernel_launch(amp_qkv_kernel<amp_q8_0f, P, NP>, lp, a, xc, (int) K, rb2);
    } else if (t1 == GGML_TYPE_Q4_K) {
        ggml_cuda_kernel_launch(amp_qkv_f32_kernel<amp_q4_k, P, NP>, lp, a, act, xc, (int) K, n1, rb1, rb2);
    } else if (t1 == GGML_TYPE_Q5_K) {
        ggml_cuda_kernel_launch(amp_qkv_f32_kernel<amp_q5_k, P, NP>, lp, a, act, xc, (int) K, n1, rb1, rb2);
    } else {
        GGML_ASSERT(t1 == GGML_TYPE_Q6_K);
        ggml_cuda_kernel_launch(amp_qkv_f32_kernel<amp_q6_k, P, NP>, lp, a, act, xc, (int) K, n1, rb1, rb2);
    }
    CUDA_CHECK(cudaGetLastError());
}
