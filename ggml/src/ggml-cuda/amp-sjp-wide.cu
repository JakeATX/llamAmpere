// Keys and values on their way into an SJ-KVaRN 4/4 cache (or a plain one that is rotated as well) of 256-wide heads, see amp-sjp.cuh: norm, rotation by position, rotation of the cache and the F16 or
// Q8_0 row; the queries of these tokens as well, with an F32 result. A warp holds a head, eight values per lane: v[0] has values 4*lane .., v[1] values 128 + 4*lane ..
#include "amp-sjp.cuh"
#include "amp-head-norm.cuh"
#include "amp-qkp.cuh"
#include "amp-rot.cuh"
#include "ggml-impl.h"
#include "ggml-defaults.h"
#include "q8p.cuh"

#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>

struct amp_sjpw_part {
    const float *   x;
    int64_t         sx1, sx2; // values from head to head, from token to token
    const float *   gamma;    // or nullptr
    bool            normed;
    float           eps;
    int             half;     // pairs of the rotation by position, 0 = none
    bool            apart;    // pairs (i, i + half), or (2i, 2i + 1) over the whole head
    char *          cache;
    size_t          cache_nb;
    const int64_t * idx;
    bool            q8;
    bool            query;    // cache, cache_nb: the F32 result, tokens apart
    bool            rot;      // the rotation of the cache
    int             H;
};

struct amp_sjpw_args {
    amp_sjpw_part          p[3];
    ggml_cuda_amp_qkp_rows rope;   // of the parts that have one
    int                    end[3]; // warps' worth of the parts up to and with this one
    int                    T;
};

static constexpr int AMP_SJPW_WARPS = 4;

template <int HEADS> // of a warp, on one token
__launch_bounds__(32*AMP_SJPW_WARPS)
static __global__ void amp_sjpw_kernel(const amp_sjpw_args a) {
    const int lane = threadIdx.x;
    int       item = (int) blockIdx.x*AMP_SJPW_WARPS + threadIdx.y;
    if (item >= a.end[2]) {
        return;
    }
    const int part = (item >= a.end[0]) + (item >= a.end[1]);
    const amp_sjpw_part & p = a.p[part];
    item -= part > 0 ? a.end[part - 1] : 0;
    const int g   = (p.H + HEADS - 1)/HEADS;
    const int tok = item/g;
    const int h0  = (item - tok*g)*HEADS;
    float4 w[2] = { make_float4(1.0f, 1.0f, 1.0f, 1.0f), make_float4(1.0f, 1.0f, 1.0f, 1.0f) };
    if (p.gamma) {
        w[0] = ((const float4 *) p.gamma)[lane];
        w[1] = ((const float4 *) p.gamma)[32 + lane];
    }
    // pairs apart: 128 of them lie in one lane, fewer in two lanes `across` apart, both compute the angle
    const int  across = p.apart && p.half < 128 ? p.half/4 : 0;
    const bool second = across != 0 && (lane & across) != 0;
    const bool turns  = p.half != 0 && (across == 0 || lane < 2*across);
    float c[4] = {}, s[4] = {};
    if (turns) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // not apart: lane has pairs 2*lane, 2*lane + 1 and 64 + these
            amp_qkp_angle(a.rope, tok, p.apart ? 4*(lane - (second ? across : 0)) + i : 64*(i >> 1) + 2*lane + (i & 1), c[i], s[i]);
        }
    }
    char * row = p.cache + (size_t) (p.query ? tok : p.idx[tok])*p.cache_nb;
    const int part_bytes = p.q8 ? 4*(2 + 32) : 256; // 128 values
    for (int h = h0; h < min(p.H, h0 + HEADS); ++h) {
        const float4 * x = (const float4 *) (p.x + tok*p.sx2 + h*p.sx1);
        float4 v[2] = { x[lane], x[32 + lane] };
        if (p.normed) {
            const float f = rsqrtf(amp_head_squares(v)/256 + p.eps);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                v[e] = make_float4(f*v[e].x*w[e].x, f*v[e].y*w[e].y, f*v[e].z*w[e].z, f*v[e].w*w[e].w);
            }
        }
        if (p.half) {
            if (across) {
                const float4 o = make_float4(__shfl_xor_sync(0xffffffffu, v[0].x, across), __shfl_xor_sync(0xffffffffu, v[0].y, across),
                        __shfl_xor_sync(0xffffffffu, v[0].z, across), __shfl_xor_sync(0xffffffffu, v[0].w, across));
                if (turns && !second) {
                    v[0] = make_float4(v[0].x*c[0] - o.x*s[0], v[0].y*c[1] - o.y*s[1], v[0].z*c[2] - o.z*s[2], v[0].w*c[3] - o.w*s[3]);
                } else if (turns) {
                    v[0] = make_float4(o.x*s[0] + v[0].x*c[0], o.y*s[1] + v[0].y*c[1], o.z*s[2] + v[0].z*c[2], o.w*s[3] + v[0].w*c[3]);
                }
            } else if (p.apart) {
                const float4 y = v[0], z = v[1];
                v[0] = make_float4(y.x*c[0] - z.x*s[0], y.y*c[1] - z.y*s[1], y.z*c[2] - z.z*s[2], y.w*c[3] - z.w*s[3]);
                v[1] = make_float4(y.x*s[0] + z.x*c[0], y.y*s[1] + z.y*c[1], y.z*s[2] + z.z*c[2], y.w*s[3] + z.w*c[3]);
            } else {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float4 y = v[e];
                    v[e] = make_float4(y.x*c[2*e] - y.y*s[2*e], y.x*s[2*e] + y.y*c[2*e], y.z*c[2*e + 1] - y.w*s[2*e + 1], y.z*s[2*e + 1] + y.w*c[2*e + 1]);
                }
            }
        }
        if (p.rot) {
            amp_rotate256(v, lane);
        }
        if (p.query) {
            float4 * y = (float4 *) row + 64*h;
            y[lane]      = v[0];
            y[32 + lane] = v[1];
            continue;
        }
        amp_sjp_store<false>(v[0], p.q8, row + (size_t) (2*h)*part_bytes,     lane);
        amp_sjp_store<false>(v[1], p.q8, row + (size_t) (2*h + 1)*part_bytes, lane);
    }
}

bool ggml_cuda_amp_sjp_wide_on(const int device) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJP_WIDE");
        return e && *e ? (atoi(e) & 1) != 0 : !ggml_defaults_legacy();
    }();
    return on && ggml_cuda_amp_sjp_on(device);
}

bool ggml_cuda_amp_sjp_wide_query() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJP_WIDE");
        return e && *e ? (atoi(e) & 2) != 0 : !ggml_defaults_legacy();
    }();
    return on;
}

// pairs 0 .. half - 1 of a head of 256
static bool amp_sjpw_rope(const ggml_tensor * t, const int T, amp_sjpw_part & p, ggml_cuda_amp_qkp_rows & r) {
    const int32_t * o = (const int32_t *) t->op_params;
    const ggml_tensor * pos = t->src[1], * ff = t->src[2];
    const int  nd    = o[1];
    const bool multi = o[2] == GGML_ROPE_TYPE_MROPE || o[2] == GGML_ROPE_TYPE_IMROPE;
    if (o[15] != 0 || pos == nullptr || pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) || pos->ne[0] < (int64_t) T*(multi ? 4 : 1) ||
            (ff && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff) || ff->ne[0] < nd/2))) {
        return false;
    }
    if (o[2] == GGML_ROPE_TYPE_NORMAL ? nd != 256 : (!multi && o[2] != GGML_ROPE_TYPE_NEOX) || (nd != 32 && nd != 64 && nd != 128 && nd != 256)) {
        return false;
    }
    if (multi && o[11] + o[12] + o[13] + o[14] <= 0) {
        return false;
    }
    p.half  = nd/2;
    p.apart = o[2] != GGML_ROPE_TYPE_NORMAL;
    float f[6]; // freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow
    memcpy(f, o + 5, sizeof(f));
    float corr[2];
    ggml_rope_yarn_corr_dims(nd, o[4], f[0], f[4], f[5], ggml_rope_get_truncate(t), corr);
    r.n            = T;
    r.pos          = (const int32_t *) pos->data;
    r.freq_factors = ff ? (const float *) ff->data : nullptr;
    r.mode         = o[2] == GGML_ROPE_TYPE_NORMAL ? 0 : o[2] == GGML_ROPE_TYPE_NEOX ? 1 : o[2] == GGML_ROPE_TYPE_MROPE ? 2 : 3;
    for (int i = 0; i < 4; ++i) {
        r.sec[i] = o[11 + i];
    }
    r.freq_scale  = f[1];
    r.ext_factor  = f[2];
    r.attn_factor = f[3];
    r.corr0       = corr[0];
    r.corr1       = corr[1];
    r.theta_scale = powf(f[0], -2.0f/nd);
    return true;
}

bool ggml_cuda_amp_sjp_wide_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_rows * run, const int n, const ggml_cuda_amp_sjp_rows * query) {
    if (!ggml_cuda_amp_sjp_wide_on(ctx.device) || n < 1 || n > 2) {
        return false;
    }
    amp_sjpw_args a{};
    a.T = run[0].T;
    const int HEADS = a.T <= 8 ? 1 : 4;
    int64_t items = 0;
    const ggml_tensor * roped = nullptr;
    for (int i = 0; i < n + (query != nullptr); ++i) {
        const bool asks = i == n;
        const ggml_cuda_amp_sjp_rows & r = asks ? *query : run[i];
        const ggml_tensor * s = r.store, * x = r.x, * g = r.gamma;
        amp_sjpw_part & p = a.p[i];
        const bool keeps = asks ? s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && ggml_nelements(s) == (int64_t) 256*r.H*r.T && (uintptr_t) s->data % 16 == 0 :
            (s->type == GGML_TYPE_F16 || s->type == GGML_TYPE_Q8_0) && s->src[1]->type == GGML_TYPE_I64 && ggml_is_contiguous(s->src[1]) && ggml_nelements(s->src[1]) == r.T &&
            s->nb[0] == ggml_type_size(s->type) && s->ne[0] == (int64_t) 256*r.H && s->ne[2]*s->ne[3] == 1 && ((uintptr_t) s->data | s->nb[1]) % (s->type == GGML_TYPE_F16 ? 8 : 2) == 0;
        if (r.D != 256 || r.T != a.T || r.bias != nullptr || !keeps ||
                x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ggml_nelements(x) != (int64_t) 256*r.H*r.T ||
                (g && (g->type != GGML_TYPE_F32 || !ggml_is_contiguous(g) || ggml_nelements(g) != 256))) {
            return false;
        }
        if (((uintptr_t) x->data | (uintptr_t) (g ? g->data : nullptr)) % 16 != 0) {
            return false;
        }
        for (const ggml_tensor * t : { x, g, r.rope ? (const ggml_tensor *) r.rope->src[1] : nullptr, r.rope ? (const ggml_tensor *) r.rope->src[2] : nullptr, s, asks ? nullptr : (const ggml_tensor *) s->src[1] }) {
            if (t != nullptr && ggml_cuda_q8p_buffer_device((t->view_src ? t->view_src : t)->buffer) != ctx.device) {
                return false;
            }
        }
        if (r.rope && ((roped && (memcmp(roped->op_params, r.rope->op_params, sizeof(roped->op_params)) != 0 || roped->src[1]->data != r.rope->src[1]->data ||
                (roped->src[2] ? roped->src[2]->data : nullptr) != (r.rope->src[2] ? r.rope->src[2]->data : nullptr))) || !amp_sjpw_rope(r.rope, r.T, p, a.rope))) {
            return false; // one table of angles
        }
        roped      = r.rope ? r.rope : roped;
        p.x        = (const float *) x->data;
        p.sx1      = 256;
        p.sx2      = (int64_t) 256*r.H;
        p.gamma    = g ? (const float *) g->data : nullptr;
        p.normed   = r.normed;
        p.eps      = r.eps;
        p.cache    = (char *) s->data;
        p.cache_nb = asks ? (size_t) 256*r.H*sizeof(float) : s->nb[1];
        p.idx      = asks ? nullptr : (const int64_t *) s->src[1]->data;
        p.q8       = s->type == GGML_TYPE_Q8_0;
        p.query    = asks;
        p.rot      = !asks || s->op == GGML_OP_TURBO_WHT;
        p.H        = r.H;
        items     += (int64_t) r.T*((r.H + HEADS - 1)/HEADS);
        if (items > INT_MAX/2) {
            return false;
        }
        for (int k = i; k < 3; ++k) {
            a.end[k] = (int) items;
        }
    }
    const ggml_cuda_kernel_launch_params lp(dim3((uint32_t) ((items + AMP_SJPW_WARPS - 1)/AMP_SJPW_WARPS), 1, 1), dim3(32, AMP_SJPW_WARPS, 1), 0, ctx.stream());
    if (HEADS == 1) {
        ggml_cuda_kernel_launch(amp_sjpw_kernel<1>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_sjpw_kernel<4>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged[2][2] = {};
    if (!logged[a.T >= 128][query != nullptr].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJP_WIDE] %s%s into a rotated cache of 256-wide heads in one launch (first: %d heads, %d tokens, norm %d, %d values rotated by position, %s rows); "
                "GGML_CUDA_AMP_SJP_WIDE=0 turns it off\n", query ? "queries turned, " : "", n == 2 ? "keys and values" : "keys or values", run[0].H, a.T, run[0].normed || run[n - 1].normed,
                2*std::max(a.p[0].half, a.p[1].half), ggml_type_name(run[0].store->type));
    }
    return true;
}
