// See amp-qkp.cuh. The arithmetic of a value is the one of rms_norm_f32 and rope_neox / rope_norm / rope_multi; the squares are added up in another order
#include "amp-qkp.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <climits>
#include <cstdlib>

struct amp_qkp_args {
    ggml_cuda_amp_qkp_rows p[3];
    int                    end[3]; // first block behind part i
};

static constexpr int AMP_QKP_WARPS = 4;
static constexpr int AMP_QKP_HEADS = 8; // of a warp, on one token

static __device__ __forceinline__ void amp_qkp_angle(const ggml_cuda_amp_qkp_rows & a, const int tok, const int pair, float & c, float & s) {
    int at = tok;
    if (a.mode >= 2) { // as rope_multi
        const int sector = pair % (a.sec[0] + a.sec[1] + a.sec[2] + a.sec[3]);
        int axis = 3;
        if (a.mode == 3) {
            if (sector % 3 == 1 && sector < 3*a.sec[1]) {
                axis = 1;
            } else if (sector % 3 == 2 && sector < 3*a.sec[2]) {
                axis = 2;
            } else if (sector % 3 == 0 && sector < 3*a.sec[0]) {
                axis = 0;
            }
        } else if (sector < a.sec[0]) {
            axis = 0;
        } else if (sector < a.sec[0] + a.sec[1]) {
            axis = 1;
        } else if (sector < a.sec[0] + a.sec[1] + a.sec[2]) {
            axis = 2;
        }
        at += axis*a.n;
    }
    const float base   = a.pos[at]*powf(a.theta_scale, (float) pair);
    const float extrap = a.freq_factors ? base/a.freq_factors[pair] : base;
    const float interp = a.freq_scale*extrap;
    float theta = interp, mscale = a.attn_factor;
    if (a.ext_factor != 0.0f) {
        const float y   = (pair - a.corr0)/max(0.001f, a.corr1 - a.corr0);
        const float mix = (1.0f - min(1.0f, max(0.0f, y)))*a.ext_factor;
        theta   = interp*(1 - mix) + extrap*mix;
        mscale *= 1.0f + 0.1f*logf(1.0f/a.freq_scale);
    }
    c = cosf(theta)*mscale;
    s = sinf(theta)*mscale;
}

// 2N values of a row per lane: v0 and v1 are the halves of N pairs. Whole vectors, so the 32 lanes read or write neighbouring bytes
template <int N>
static __device__ __forceinline__ void amp_qkp_load(const float * row, const bool apart, const int half_d, float (&v0)[N], float (&v1)[N]) {
    const int lane = threadIdx.x;
    float f[2*N];
    const float * p0 = row + (apart ? N*lane : 2*N*lane);
    const float * p1 = apart ? row + half_d + N*lane : p0 + N;
    if constexpr (N == 4) {
        const float4 a = *(const float4 *) p0, b = *(const float4 *) p1;
        f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
    } else if constexpr (N == 2) {
        const float2 a = *(const float2 *) p0, b = *(const float2 *) p1;
        f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    } else {
        f[0] = *p0; f[1] = *p1;
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v0[i] = apart ? f[i]     : f[2*i];
        v1[i] = apart ? f[N + i] : f[2*i + 1];
    }
}

template <int N>
static __device__ __forceinline__ void amp_qkp_order(const float (&v0)[N], const float (&v1)[N], const bool apart, float (&f)[2*N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        f[apart ? i     : 2*i]     = v0[i];
        f[apart ? N + i : 2*i + 1] = v1[i];
    }
}

template <int N> // 32 pairs of values per N: heads of 64*N
__launch_bounds__(32*AMP_QKP_WARPS)
static __global__ void amp_qkp_kernel(const amp_qkp_args args) {
    constexpr int D = 64*N;
    const int part = (int) blockIdx.x >= args.end[0] ? ((int) blockIdx.x >= args.end[1] ? 2 : 1) : 0;
    const ggml_cuda_amp_qkp_rows & a = args.p[part];
    const int lane  = threadIdx.x;
    const int item  = ((int) blockIdx.x - (part ? args.end[part - 1] : 0))*AMP_QKP_WARPS + threadIdx.y;
    const int g     = (a.H + AMP_QKP_HEADS - 1)/AMP_QKP_HEADS;
    const int tok   = item/g;
    const int h0    = (item - tok*g)*AMP_QKP_HEADS;
    if (tok >= a.n) {
        return;
    }
    const bool turned = a.gamma != nullptr;
    const bool apart  = a.mode != 0;
    const float * x   = a.x + tok*a.sx2;
    float *       dst = a.dst + tok*a.sd2;
    half *      cache = nullptr;
    if (a.cache) {
        const int64_t row = a.idx_i64 ? ((const int64_t *) a.idx)[tok*a.idx_step] : (int64_t) ((const int32_t *) a.idx)[tok*a.idx_step];
        cache = (half *) (a.cache + row*a.cache_nb);
    }
    float c[N], s[N], g0[N], g1[N];
    if (turned) {
        amp_qkp_load<N>(a.gamma, apart, D/2, g0, g1);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            amp_qkp_angle(a, tok, N*lane + i, c[i], s[i]);
        }
    }
    const int h1 = min(a.H, h0 + AMP_QKP_HEADS);
    for (int h = h0; h < h1; ++h) {
        float v0[N], v1[N], f[2*N];
        amp_qkp_load<N>(x + h*a.sx1, apart, D/2, v0, v1);
        if (turned) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < N; ++i) {
                sum += v0[i]*v0[i] + v1[i]*v1[i];
            }
            const float scale = rsqrtf(warp_reduce_sum<32>(sum)/D + a.eps); // the whole head is read before any lane stores: x and dst may be the same row
#pragma unroll
            for (int i = 0; i < N; ++i) {
                const float y0 = scale*v0[i]*g0[i];
                const float y1 = scale*v1[i]*g1[i];
                v0[i] = y0*c[i] - y1*s[i];
                v1[i] = y0*s[i] + y1*c[i];
            }
        }
        amp_qkp_order<N>(v0, v1, apart, f);
        const int o0 = apart ? N*lane : 2*N*lane, o1 = apart ? D/2 + N*lane : o0 + N;
        if (a.dst) {
            float * d = dst + h*a.sd1;
            if constexpr (N == 4) {
                *(float4 *) (d + o0) = make_float4(f[0], f[1], f[2], f[3]);
                *(float4 *) (d + o1) = make_float4(f[4], f[5], f[6], f[7]);
            } else if constexpr (N == 2) {
                *(float2 *) (d + o0) = make_float2(f[0], f[1]);
                *(float2 *) (d + o1) = make_float2(f[2], f[3]);
            } else {
                d[o0] = f[0];
                d[o1] = f[1];
            }
        }
        if (cache) {
            half * d = cache + h*D;
            if constexpr (N == 1) {
                d[o0] = __float2half(f[0]);
                d[o1] = __float2half(f[1]);
            } else {
#pragma unroll
                for (int i = 0; i < N; i += 2) {
                    *(half2 *) (d + o0 + i) = __floats2half2_rn(f[i],     f[i + 1]);
                    *(half2 *) (d + o1 + i) = __floats2half2_rn(f[N + i], f[N + i + 1]);
                }
            }
        }
    }
}

static bool amp_qkp_on(const int cc) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_QKP");
        return e && e[0] ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    return on && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 890;
}

bool ggml_cuda_amp_qkp(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_qkp_rows (&part)[3]) {
    if (!amp_qkp_on(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    int D = 0, first = -1;
    int64_t blocks = 0;
    amp_qkp_args a{};
    for (int i = 0; i < 3; ++i) {
        const ggml_cuda_amp_qkp_rows & p = part[i];
        a.p[i] = p;
        if (p.x) {
            const int64_t vec = p.D/64*4; // bytes of a lane's vector
            if ((D && p.D != D) || (p.D != 64 && p.D != 128 && p.D != 256) || p.n < 16 || p.H < 1 ||
                    ((uintptr_t) p.x | (uintptr_t) p.dst | (uintptr_t) p.gamma) % vec != 0 || (p.sx1 | p.sx2 | p.sd1 | p.sd2) % (vec/4) != 0 ||
                    ((uintptr_t) p.cache | p.cache_nb) % sizeof(half2) != 0) {
                return false;
            }
            D     = p.D;
            first = first < 0 ? i : first;
            blocks += ((int64_t) p.n*((p.H + AMP_QKP_HEADS - 1)/AMP_QKP_HEADS) + AMP_QKP_WARPS - 1)/AMP_QKP_WARPS;
        }
        if (blocks > INT_MAX) {
            return false;
        }
        a.end[i] = (int) blocks;
    }
    if (first < 0) {
        return false;
    }
    const ggml_cuda_kernel_launch_params lp(dim3((uint32_t) blocks, 1, 1), dim3(32, AMP_QKP_WARPS, 1), 0, ctx.stream());
    switch (D) {
        case 64:  ggml_cuda_kernel_launch(amp_qkp_kernel<1>, lp, a); break;
        case 128: ggml_cuda_kernel_launch(amp_qkp_kernel<2>, lp, a); break;
        default:  ggml_cuda_kernel_launch(amp_qkp_kernel<4>, lp, a); break;
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        const ggml_cuda_amp_qkp_rows & p = part[first];
        GGML_LOG_WARN("[AMP_QKP] norm, rotation and cache write of a prompt's heads in one launch (first: %d heads of %d, %d tokens%s); GGML_CUDA_AMP_QKP=0 turns it off\n",
                p.H, p.D, p.n, p.gamma ? "" : ", cache write only");
    }
    return true;
}
