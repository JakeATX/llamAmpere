// See amp-sjp.cuh. A warp holds a head of 128 in its lanes and takes eight heads of a token, so both launches are bound by the memory they read and write.
#include "amp-sjp.cuh"
#include "amp-rot.cuh"
#include "amp-fa-act.cuh"
#include "amp-sj.cuh"
#include "ggml-inksj.h"
#include "ggml-inksjd128.h"
#include "ggml-impl.h"
#include "q8p.cuh"
#include "sjkvarn-seal-keep.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>

struct amp_sjp_args {
    const float *   x;
    float *         y;
    const float *   bias;
    const float *   gamma; // or nullptr: no norm
    float           eps;
    const int32_t * pos;
    const float *   freq_factors;
    int             H, T, h0, n_h;
    int             mode; // 0 pairs (2i, 2i + 1), 1 pairs (i, i + 64), -1 no rope
    float           freq_scale, ext_factor, attn_factor, corr0, corr1, theta_scale;
    amp_fa_act      act;  // y set: the result as 8-bit rows of the mat-mul that reads it, y above is not written
    // rows for the cache instead of y
    char *          cache;
    size_t          cache_nb;
    const int64_t * idx;
    bool            q8;
};

static constexpr int AMP_SJP_WARPS = 4;
static constexpr int AMP_SJP_HEADS = 8;

// as rope_neox and rope_norm
static __device__ __forceinline__ void amp_sjp_turn(const amp_sjp_args & a, const int tok, const int pair, float & c, float & s) {
    const float base   = a.pos[tok]*powf(a.theta_scale, (float) pair);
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

// amp_rotate<0> for a lane that holds values 2l, 2l + 1, 64 + 2l, 65 + 2l: the same sums, bit 6 of the index ahead of bits 1 to 5
static __device__ __forceinline__ float4 amp_sjp_rotate_apart(float4 v, const int lane) {
    const auto flip = [](const float x, const uint32_t bit) { return __uint_as_float(__float_as_uint(x) ^ (bit << 31)); };
    const int w = lane >> 4, b = 2*(lane & 15);
    const uint32_t s0 = (uint32_t) TURBO_WHT_SIGNBITS1[w] >> b, s1 = (uint32_t) TURBO_WHT_SIGNBITS1[w + 2] >> b;
    const uint32_t t0 = (uint32_t) TURBO_WHT_SIGNBITS2[w] >> b, t1 = (uint32_t) TURBO_WHT_SIGNBITS2[w + 2] >> b;
    v = make_float4(flip(v.x, s0 & 1u), flip(v.y, (s0 >> 1) & 1u), flip(v.z, s1 & 1u), flip(v.w, (s1 >> 1) & 1u));
    v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float4 p = make_float4(__shfl_xor_sync(0xffffffffu, v.x, m), __shfl_xor_sync(0xffffffffu, v.y, m),
                __shfl_xor_sync(0xffffffffu, v.z, m), __shfl_xor_sync(0xffffffffu, v.w, m));
        const bool hi = (lane & m) != 0;
        v = make_float4(hi ? p.x - v.x : v.x + p.x, hi ? p.y - v.y : v.y + p.y, hi ? p.z - v.z : v.z + p.z, hi ? p.w - v.w : v.w + p.w);
    }
    constexpr float norm = 0.08838834764831845f; // 1/sqrt(128)
    return make_float4(flip(v.x*norm, t0 & 1u), flip(v.y*norm, (t0 >> 1) & 1u), flip(v.z*norm, t1 & 1u), flip(v.w*norm, (t1 >> 1) & 1u));
}

static __device__ __forceinline__ float4 amp_sjp_get(const float * row, const bool apart, const int lane) {
    if (!apart) {
        return *(const float4 *) (row + 4*lane);
    }
    const float2 a = *(const float2 *) (row + 2*lane), b = *(const float2 *) (row + 64 + 2*lane);
    return make_float4(a.x, a.y, b.x, b.y);
}

// One warp holds a head of 128, lane i of four values: v[0], v[1] and v[2], v[3] of the 32-value blocks b0 and b1 (the same one if the four lie together).
// As quantize_f32_q8_0_block
template <bool APART>
static __device__ __forceinline__ void amp_sjp_store(const float4 v, const bool q8, char * dst, const int lane) {
    if (!q8) {
        const half2    h[2] = { __floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w) };
        const uint32_t a = reinterpret_cast<const uint32_t &>(h[0]), b = reinterpret_cast<const uint32_t &>(h[1]);
        if constexpr (APART) {
            ((uint32_t *) dst)[lane]      = a;
            ((uint32_t *) dst)[32 + lane] = b;
        } else {
            ((uint2 *) dst)[lane] = make_uint2(a, b);
        }
        return;
    }
    constexpr int BLOCK = 2 + 32, LANES = APART ? 16 : 8;
    float m0 = fmaxf(fabsf(v.x), fabsf(v.y)), m1 = fmaxf(fabsf(v.z), fabsf(v.w));
    if constexpr (!APART) {
        m0 = fmaxf(m0, m1);
    }
#pragma unroll
    for (int k = LANES/2; k > 0; k >>= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, k));
        if constexpr (APART) {
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, k));
        }
    }
    const auto two = [](const float a, const float b, const float id) { return (uint16_t) (((int) roundf(a*id) & 0xff) | ((int) roundf(b*id) & 0xff) << 8); };
    const int   b  = lane/LANES, i = lane % LANES;
    const float d0 = m0/((1 << 7) - 1), id0 = d0 ? 1.0f/d0 : 0.0f;
    char * const p = dst + b*BLOCK;
    if (i == 0) {
        *(half *) p = __float2half(d0);
    }
    if constexpr (APART) {
        const float d1 = m1/((1 << 7) - 1), id1 = d1 ? 1.0f/d1 : 0.0f;
        if (i == 0) {
            *(half *) (p + 2*BLOCK) = __float2half(d1);
        }
        *(uint16_t *) (p + 2 + 2*i)           = two(v.x, v.y, id0);
        *(uint16_t *) (p + 2*BLOCK + 2 + 2*i) = two(v.z, v.w, id1);
    } else {
        *(uint16_t *) (p + 2 + 4*i) = two(v.x, v.y, id0);
        *(uint16_t *) (p + 4 + 4*i) = two(v.z, v.w, id0);
    }
}

template <bool ROWS>
__launch_bounds__(32*AMP_SJP_WARPS)
static __global__ void amp_sjp_in_kernel(const amp_sjp_args a) {
    const int lane = threadIdx.x;
    const int g    = (a.H + AMP_SJP_HEADS - 1)/AMP_SJP_HEADS;
    const int item = (int) blockIdx.x*AMP_SJP_WARPS + threadIdx.y;
    const int tok  = item/g;
    const int h0   = (item - tok*g)*AMP_SJP_HEADS;
    if (tok >= a.T) {
        return;
    }
    const bool apart = a.mode == 1;
    const int  bytes = a.q8 ? 4*(2 + 32) : 256; // of a head in the cache
    float c[2] = {}, s[2] = {};
    if (a.mode >= 0) {
        amp_sjp_turn(a, tok, 2*lane,     c[0], s[0]);
        amp_sjp_turn(a, tok, 2*lane + 1, c[1], s[1]);
    }
    const float4  g1  = a.gamma ? amp_sjp_get(a.gamma, apart, lane) : float4{};
    const float * x   = a.x + (size_t) tok*a.H*128;
    char *        row = ROWS ? a.cache + (size_t) a.idx[tok]*a.cache_nb : nullptr;
    for (int h = h0; h < min(a.H, h0 + AMP_SJP_HEADS); ++h) {
        float4 v = amp_sjp_get(x + h*128, apart, lane);
        if (a.bias) {
            const float4 b = amp_sjp_get(a.bias + h*128, apart, lane);
            v = make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w);
        }
        if (a.gamma) { // as amp_qkp_kernel
            const float s2 = rsqrtf(warp_reduce_sum<32>(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w)/128 + a.eps);
            v = make_float4(s2*v.x*g1.x, s2*v.y*g1.y, s2*v.z*g1.z, s2*v.w*g1.w);
        }
        float * y = a.y + ((size_t) h*a.T + tok)*128;
        if (apart) { // pairs (x, z) and (y, w)
            v = make_float4(v.x*c[0] - v.z*s[0], v.y*c[1] - v.w*s[1], v.x*s[0] + v.z*c[0], v.y*s[1] + v.w*c[1]);
            v = amp_sjp_rotate_apart(v, lane);
            if constexpr (ROWS) {
                amp_sjp_store<true>(v, a.q8, row + (size_t) h*bytes, lane);
                continue;
            }
            *(float2 *) (y + 2*lane)      = make_float2(v.x, v.y);
            *(float2 *) (y + 64 + 2*lane) = make_float2(v.z, v.w);
        } else {
            if (a.mode == 0) { // pairs (x, y) and (z, w)
                v = make_float4(v.x*c[0] - v.y*s[0], v.x*s[0] + v.y*c[0], v.z*c[1] - v.w*s[1], v.z*s[1] + v.w*c[1]);
            }
            v = amp_rotate<0>(v, lane);
            if constexpr (ROWS) {
                amp_sjp_store<false>(v, a.q8, row + (size_t) h*bytes, lane);
                continue;
            }
            *(float4 *) (y + 4*lane) = v;
        }
    }
}

__launch_bounds__(32*AMP_SJP_WARPS)
static __global__ void amp_sjp_out_kernel(const amp_sjp_args a) {
    const int lane = threadIdx.x;
    const int64_t first = ((int64_t) blockIdx.x*AMP_SJP_WARPS + threadIdx.y)*AMP_SJP_HEADS;
    const int64_t last  = min((int64_t) a.T*a.n_h, first + AMP_SJP_HEADS);
    for (int64_t r = first; r < last; ++r) {
        const int tok = (int) (r/a.n_h);
        const int h   = a.h0 + (int) (r - (int64_t) tok*a.n_h);
        const float4 o = amp_rotate<1>(*(const float4 *) (a.x + (size_t) r*128 + 4*lane), lane);
        if (a.act.y) {
            const float v[4] = { o.x, o.y, o.z, o.w };
            amp_fa_emit(a.act, tok, h - a.h0, v, lane);
        } else {
            *(float4 *) (a.y + ((size_t) tok*a.H + h)*128 + 4*lane) = o;
        }
    }
}

bool ggml_cuda_amp_sjp_on(const int device) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJP");
        return !e || !e[0] || atoi(e) != 0;
    }();
    return on && ggml_cuda_amp_sj_on(device);
}

static bool amp_sjp_gamma_fits(const ggml_tensor * g) {
    return g->type == GGML_TYPE_F32 && ggml_is_contiguous(g) && ggml_nelements(g) == 128;
}

static bool amp_sjp_rope_fits(const ggml_tensor * r, const int T) {
    const int32_t * p = (const int32_t *) r->op_params;
    const ggml_tensor * pos = r->src[1], * ff = r->src[2];
    return p[1] == 128 && p[15] == 0 && (p[2] == GGML_ROPE_TYPE_NORMAL || p[2] == GGML_ROPE_TYPE_NEOX) && pos != nullptr && pos->type == GGML_TYPE_I32 &&
        ggml_is_contiguous(pos) && pos->ne[0] >= T && (!ff || (ff->type == GGML_TYPE_F32 && ggml_is_contiguous(ff) && ff->ne[0] >= 64));
}

// the caller has checked how the nodes hang together, inksjd128.cu checks the rest of the attention node
bool ggml_cuda_amp_sjp_fits(const ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_run & run) {
    const ggml_tensor * fa = run.fa;
    const ggml_tensor * m  = fa->src[3];
    if (!ggml_cuda_amp_sjp_on(ctx.device) || !ggml_flash_attn_ext_is_ink_sj_d128_basis128(fa) || fa->src[4] != nullptr || m == nullptr || (m->type != GGML_TYPE_F16 && m->type != GGML_TYPE_I32) ||
            ggml_flash_attn_ext_get_lse(fa) != nullptr || ggml_flash_attn_ext_get_sj_kvarn_streams(fa, nullptr, 0) > 0 ||
            ggml_cuda_sj_kvarn_seal_keep_emu_enabled()) {
        return false;
    }
    const ggml_tensor * x = run.x;
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ggml_nelements(x) != (int64_t) 128*run.H*run.T || !ggml_is_contiguous(run.dst) ||
            run.dst->type != GGML_TYPE_F32 || ggml_nelements(run.dst) != ggml_nelements(x)) {
        return false;
    }
    uintptr_t al = (uintptr_t) x->data | (uintptr_t) run.dst->data;
    if (const ggml_tensor * b = run.bias) {
        if (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || b->ne[0] != 128*run.H || ggml_nrows(b) != 1) {
            return false;
        }
        al |= (uintptr_t) b->data;
    }
    if (const ggml_tensor * g = run.gamma) {
        if (!amp_sjp_gamma_fits(g)) {
            return false;
        }
        al |= (uintptr_t) g->data;
    }
    if (run.rope && !amp_sjp_rope_fits(run.rope, run.T)) {
        return false;
    }
    const ggml_tensor * used[] = { x, run.bias, run.gamma, run.rope ? run.rope->src[1] : nullptr, run.rope ? run.rope->src[2] : nullptr, fa->src[1], fa->src[2], m, run.dst };
    for (const ggml_tensor * t : used) {
        if (t != nullptr && ggml_cuda_q8p_buffer_device((t->view_src ? t->view_src : t)->buffer) != ctx.device) {
            return false;
        }
    }
    return al % 16 == 0;
}

static ggml_cuda_kernel_launch_params amp_sjp_lp(const int64_t items, cudaStream_t stream) {
    return ggml_cuda_kernel_launch_params(dim3((uint32_t) ((items + AMP_SJP_WARPS - 1)/AMP_SJP_WARPS), 1, 1), dim3(32, AMP_SJP_WARPS, 1), 0, stream);
}

static void amp_sjp_set_rope(amp_sjp_args & a, const ggml_tensor * rope) {
    a.mode = -1;
    if (rope == nullptr) {
        return;
    }
    const int32_t * p = (const int32_t *) rope->op_params;
    float f[6]; // freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow
    memcpy(f, p + 5, sizeof(f));
    float corr[2];
    ggml_rope_yarn_corr_dims(128, p[4], f[0], f[4], f[5], ggml_rope_get_truncate(rope), corr);
    a.mode         = p[2] == GGML_ROPE_TYPE_NEOX;
    a.pos          = (const int32_t *) rope->src[1]->data;
    a.freq_factors = rope->src[2] ? (const float *) rope->src[2]->data : nullptr;
    a.freq_scale   = f[1];
    a.ext_factor   = f[2];
    a.attn_factor  = f[3];
    a.corr0        = corr[0];
    a.corr1        = corr[1];
    a.theta_scale  = powf(f[0], -2.0f/128);
}

bool ggml_cuda_amp_sjp_rows_on(const int device) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJP_ROWS"); // off until measured
        return e && atoi(e) != 0;
    }();
    return on && ggml_cuda_amp_sjp_on(device);
}

bool ggml_cuda_amp_sjp_norm_on(const int device) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJP_NORM");
        return !e || !e[0] || atoi(e) != 0;
    }();
    return on && ggml_cuda_amp_sjp_rows_on(device);
}

bool ggml_cuda_amp_sjp_rows_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_rows & run) {
    const ggml_tensor * s = run.store;
    const ggml_tensor * x = run.x;
    if (!ggml_cuda_amp_sjp_rows_on(ctx.device) || (s->type != GGML_TYPE_F16 && s->type != GGML_TYPE_Q8_0) || s->src[1]->type != GGML_TYPE_I64 || !ggml_is_contiguous(s->src[1]) ||
            ggml_nelements(s->src[1]) != run.T || s->nb[0] != ggml_type_size(s->type) || s->ne[0] != (int64_t) 128*run.H || s->ne[2]*s->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ggml_nelements(x) != (int64_t) 128*run.H*run.T || (run.rope && !amp_sjp_rope_fits(run.rope, run.T)) || (run.gamma && !amp_sjp_gamma_fits(run.gamma))) {
        return false;
    }
    const ggml_tensor * b = run.bias;
    if (b && (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || b->ne[0] != 128*run.H || ggml_nrows(b) != 1)) {
        return false;
    }
    if (((uintptr_t) x->data | (uintptr_t) (b ? b->data : nullptr) | (uintptr_t) (run.gamma ? run.gamma->data : nullptr)) % 16 != 0 || ((uintptr_t) s->data | s->nb[1]) % (s->type == GGML_TYPE_F16 ? 8 : 2) != 0) {
        return false;
    }
    const ggml_tensor * used[] = { x, b, run.gamma, run.rope ? run.rope->src[1] : nullptr, run.rope ? run.rope->src[2] : nullptr, s, s->src[1] };
    for (const ggml_tensor * t : used) {
        if (t != nullptr && ggml_cuda_q8p_buffer_device((t->view_src ? t->view_src : t)->buffer) != ctx.device) {
            return false;
        }
    }
    amp_sjp_args a{};
    a.x        = (const float *) x->data;
    a.bias     = b ? (const float *) b->data : nullptr;
    a.H        = run.H;
    a.T        = run.T;
    a.cache    = (char *) s->data;
    a.cache_nb = s->nb[1];
    a.gamma    = run.gamma ? (const float *) run.gamma->data : nullptr;
    a.eps      = run.eps;
    a.idx      = (const int64_t *) s->src[1]->data;
    a.q8       = s->type == GGML_TYPE_Q8_0;
    amp_sjp_set_rope(a, run.rope);
    ggml_cuda_kernel_launch(amp_sjp_in_kernel<true>, amp_sjp_lp((int64_t) run.T*((run.H + AMP_SJP_HEADS - 1)/AMP_SJP_HEADS), ctx.stream()), a);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJP_ROWS] prompt: keys and values into an SJ-KVaRN 4/4 cache in one launch each (first: %d heads, %d tokens, bias %d, norm %d, rope %d, %s rows); "
                "GGML_CUDA_AMP_SJP_ROWS=0 turns it off\n", run.H, run.T, b != nullptr, run.gamma != nullptr, run.rope != nullptr, ggml_type_name(s->type));
    }
    return true;
}

void ggml_cuda_amp_sjp_in(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_run & run, float * q) {
    amp_sjp_args a{};
    a.x    = (const float *) run.x->data;
    a.y    = q;
    a.bias = run.bias ? (const float *) run.bias->data : nullptr;
    a.H    = run.H;
    a.T    = run.T;
    a.gamma = run.gamma ? (const float *) run.gamma->data : nullptr;
    a.eps   = run.eps;
    amp_sjp_set_rope(a, run.rope);
    ggml_cuda_kernel_launch(amp_sjp_in_kernel<false>, amp_sjp_lp((int64_t) run.T*((run.H + AMP_SJP_HEADS - 1)/AMP_SJP_HEADS), ctx.stream()), a);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJP] prompt attention on an SJ-KVaRN 4/4 cache of paired heads: one launch on either side (first: %d heads, %d tokens, bias %d, norm %d, rope %d); "
                "GGML_CUDA_AMP_SJP=0 turns it off\n", run.H, run.T, run.bias != nullptr, run.gamma != nullptr, run.rope != nullptr);
    }
}

void ggml_cuda_amp_sjp_out(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_run & run, const float * o, const int h0, const int n_h) {
    amp_sjp_args a{};
    a.x   = o;
    a.y   = (float *) run.dst->data;
    a.H   = run.H;
    a.T   = run.T;
    a.h0  = h0;
    a.n_h = n_h;
    a.act = ggml_cuda_fa_act_part(a.y + (size_t) h0*128, 128, n_h, run.T, 128*sizeof(float), (size_t) run.H*128*sizeof(float));
    ggml_cuda_kernel_launch(amp_sjp_out_kernel, amp_sjp_lp(((int64_t) run.T*n_h + AMP_SJP_HEADS - 1)/AMP_SJP_HEADS, ctx.stream()), a);
    CUDA_CHECK(cudaGetLastError());
}
