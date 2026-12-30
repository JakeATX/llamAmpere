// Weights of 34-byte blocks (Q8_0) with the activations in F32: the products are exact up to the rounding of the sums.
#include "amp-mla-front.cuh"
#include "amp-attn.cuh"
#include "amp-qkv-kernel.cuh"
#include "amp-q8f.cuh"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "set-rows-sjkvarn-rot.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int AMP_MLF_W  = 4; // warps of a block
static constexpr int AMP_MLF_NR = 4; // rows of a warp
static constexpr int AMP_MLF_U  = 8; // tokens at most

struct amp_mlf_args {
    const char *    wb;                    // K_B: [no, L, H]
    size_t          wb_row, wb_head;
    const char *    wa;                    // [K, L + R]; null: raw is there already
    size_t          wa_row;
    const char *    q;                     // what K_B multiplies: no floats per head and token
    size_t          q_head, q_tok;
    const char *    qr;                    // Q's position part: R floats per head and token
    size_t          qr_head, qr_tok;
    const char *    x;                     // K floats per token
    size_t          x_tok;
    float *         dst;                   // [L + R, H, n]
    char *          cache;                 // F16
    size_t          cache_row;
    const int64_t * idx;
    const float *   gamma;                 // L
    float *         raw;                   // the latent K before its norm and rotation: L + R floats per token
    size_t          raw_tok;               // floats from token to token
    uint32_t *      count;                 // finished blocks of wa, zero between launches
    ggml_cuda_amp_rope rope;
    float           theta_scale, eps;
    int             no, L, R, H, K, n;
    uint32_t        blk_a, blk_r;          // blocks of the latent K, blocks of the rotation of Q (one per token); the others belong to K_B
};

// sums of s[0..3] over the warp: lane l gets the one of s[l % 4]
static __device__ __forceinline__ float amp_mlf_sum4(const float (&s)[AMP_MLF_NR], const int lane) {
    float       a = lane & 1 ? s[1] : s[0];
    float       c = lane & 1 ? s[3] : s[2];
    a += __shfl_xor_sync(0xffffffffu, lane & 1 ? s[0] : s[1], 1);
    c += __shfl_xor_sync(0xffffffffu, lane & 1 ? s[2] : s[3], 1);
    float e = lane & 2 ? c : a;
    e += __shfl_xor_sync(0xffffffffu, lane & 2 ? a : c, 2);
    e += __shfl_xor_sync(0xffffffffu, e, 4);
    e += __shfl_xor_sync(0xffffffffu, e, 8);
    e += __shfl_xor_sync(0xffffffffu, e, 16);
    return e;
}

static __device__ __forceinline__ ggml_cuda_amp_rope amp_mlf_rope_of(const ggml_cuda_amp_rope & r, const int t) {
    ggml_cuda_amp_rope p = r;
    p.pos += t;
    return p;
}

// the warp's rows of one head of K_B times every token
template <int U>
static __device__ __forceinline__ void amp_mlf_qk(const amp_mlf_args & a, const int b, const int warp, const int lane) {
    const int  per   = a.L/(AMP_MLF_W*AMP_MLF_NR);
    const int  head  = b/per;
    const int  row   = (b % per)*(AMP_MLF_W*AMP_MLF_NR) + warp*AMP_MLF_NR;
    const bool mine  = lane < a.no/8;    // 8 columns a lane
    const int  l     = mine ? lane : 0;
    const amp_q8_0f::lane L = amp_q8_0f::mk_lane(l);
    const char * p = a.wb + head*a.wb_head + row*a.wb_row + (l >> 2)*amp_q8_0f::bs;
    amp_q8_0f::hot w[AMP_MLF_NR];
#pragma unroll
    for (int r = 0; r < AMP_MLF_NR; ++r) {
        amp_q8_0f::load(w[r], p + r*a.wb_row, L);
    }
#pragma unroll
    for (int t = 0; t < U; ++t) {
        if (U > 1 && t >= a.n) {
            break;
        }
        const amp_q8_0f::act y = amp_q8_0f::load_act(a.q + head*a.q_head + t*a.q_tok, 0, l >> 2, L);
        float s[AMP_MLF_NR];
#pragma unroll
        for (int r = 0; r < AMP_MLF_NR; ++r) {
            const float v = amp_q8_0f::dot(w[r], y, L, p + r*a.wb_row);
            s[r] = mine ? v : 0.0f;
        }
        const float v = amp_mlf_sum4(s, lane);
        if (lane < AMP_MLF_NR) {
            a.dst[((size_t) t*a.H + head)*(a.L + a.R) + row + lane] = v;
        }
    }
}

// the position part of Q of token t, every head
static __device__ __forceinline__ void amp_mlf_qr(const amp_mlf_args & a, const int t, const int warp, const int lane) {
    constexpr int NH = 8;
    float c, s;
    amp_rope_angle(amp_mlf_rope_of(a.rope, t), a.theta_scale, lane, c, s);
    if (lane >= a.R/2) {
        return;
    }
    for (int h0 = warp; h0 < a.H; h0 += AMP_MLF_W*NH) {
        float2 v[NH];
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            const int h = min(h0 + j*AMP_MLF_W, a.H - 1);
            v[j] = __ldg((const float2 *) (a.qr + h*a.qr_head + t*a.qr_tok) + lane);
        }
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            const int h = h0 + j*AMP_MLF_W;
            if (h < a.H) {
                ((float2 *) (a.dst + ((size_t) t*a.H + h)*(a.L + a.R) + a.L))[lane] = make_float2(v[j].x*c - v[j].y*s, v[j].x*s + v[j].y*c);
            }
        }
    }
}

// norm, rotation and cache row of the latent K of token t, by one warp
static __device__ __forceinline__ void amp_mlf_k_row(const amp_mlf_args & a, const int t, const int lane) {
    const float * raw = a.raw + (size_t) t*a.raw_tok;
    char *        out = a.cache + a.idx[t]*(int64_t) a.cache_row;
    float sum = 0.0f;
    for (int j = lane; j < a.L/4; j += 32) {
        const float4 v = ((const float4 *) raw)[j];
        sum += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    const float m = rsqrtf(warp_reduce_sum<32>(sum)/a.L + a.eps);
    for (int j = lane; j < a.L/4; j += 32) {
        const float4 v = ((const float4 *) raw)[j];
        const float4 g = __ldg((const float4 *) a.gamma + j);
        ((uint2 *) out)[j] = make_uint2(amp_h2_bits(v.x*m*g.x, v.y*m*g.y), amp_h2_bits(v.z*m*g.z, v.w*m*g.w));
    }
    if (lane < a.R/2) {
        float c, s;
        amp_rope_angle(amp_mlf_rope_of(a.rope, t), a.theta_scale, lane, c, s);
        const float2 v = ((const float2 *) (raw + a.L))[lane];
        ((uint32_t *) (out + a.L*sizeof(half)))[lane] = amp_h2_bits(v.x*c - v.y*s, v.x*s + v.y*c);
    }
}

// the block's rows of the latent K times every token; the last block writes the cache rows
template <int U>
static __device__ __forceinline__ void amp_mlf_k(const amp_mlf_args & a, const int warp, const int lane) {
    __shared__ float part[AMP_MLF_W][U][AMP_MLF_NR];
    __shared__ int   last;
    const int  row = blockIdx.x*AMP_MLF_NR;
    const amp_q8_0f::lane L = amp_q8_0f::mk_lane(lane);
    const char * p = a.wa + row*a.wa_row;
    float s[U][AMP_MLF_NR] = {};
    const int nb = a.K/32;
    for (int k = warp*8 + (lane >> 2); k < nb; k += AMP_MLF_W*8) {
        amp_q8_0f::hot w[AMP_MLF_NR];
#pragma unroll
        for (int r = 0; r < AMP_MLF_NR; ++r) {
            amp_q8_0f::load(w[r], p + r*a.wa_row + (size_t) k*amp_q8_0f::bs, L);
        }
#pragma unroll
        for (int t = 0; t < U; ++t) {
            if (U > 1 && t >= a.n) {
                break;
            }
            const amp_q8_0f::act y = amp_q8_0f::load_act(a.x + t*a.x_tok, 0, k, L);
#pragma unroll
            for (int r = 0; r < AMP_MLF_NR; ++r) {
                s[t][r] += amp_q8_0f::dot(w[r], y, L, p + r*a.wa_row + (size_t) k*amp_q8_0f::bs);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < U; ++t) {
        const float v = amp_mlf_sum4(s[t], lane);
        if (lane < AMP_MLF_NR) {
            part[warp][t][lane] = v;
        }
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        if (lane < AMP_MLF_NR) {
#pragma unroll
            for (int t = 0; t < U; ++t) {
                if (t < a.n) {
                    a.raw[(size_t) t*a.raw_tok + row + lane] = (part[0][t][lane] + part[1][t][lane]) + (part[2][t][lane] + part[3][t][lane]);
                }
            }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            const bool end = atomicAdd(a.count, 1u) == a.blk_a - 1;
            if (end) {
                *a.count = 0;
            }
            last = end;
        }
    }
    __syncthreads();
    if (last) {
        __threadfence();
        for (int t = warp; t < a.n; t += AMP_MLF_W) {
            amp_mlf_k_row(a, t, lane);
        }
    }
}

template <int U>
__launch_bounds__(32*AMP_MLF_W)
static __global__ void amp_mla_front_kernel(const amp_mlf_args a) {
    const int warp = threadIdx.y, lane = threadIdx.x;
    if (blockIdx.x < a.blk_a) {
        if (a.wa != nullptr) {
            amp_mlf_k<U>(a, warp, lane);
        } else {
            for (int t = warp; t < a.n; t += AMP_MLF_W) {
                amp_mlf_k_row(a, t, lane);
            }
        }
    } else if (blockIdx.x < a.blk_a + a.blk_r) {
        amp_mlf_qr(a, blockIdx.x - a.blk_a, warp, lane);
    } else {
        amp_mlf_qk<U>(a, blockIdx.x - a.blk_a - a.blk_r, warp, lane);
    }
}

static int amp_mlf_mode() {
    static const int m = [] { const char * e = getenv("GGML_CUDA_AMP_MLA_FRONT"); return e && *e ? atoi(e) : 0; }();
    return m;
}

static bool amp_mlf_noop(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
}

// the tensor under views of t whose first byte is `off` bytes behind its own
static bool amp_mlf_is(const ggml_tensor * t, const ggml_tensor * base, const size_t off) {
    const char * p = (const char *) t->data;
    while (t != base && amp_mlf_noop(t) && t->src[0] != nullptr) {
        t = t->src[0];
    }
    return t == base && p == (const char *) base->data + off;
}

static bool amp_mlf_weight(const ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_type type) {
    return w->type == type && w->view_src == nullptr && w->buffer != nullptr && w->buffer->buft == ggml_backend_cuda_buffer_type(ctx.device) &&
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && ggml_is_contiguous(w);
}

static bool amp_mlf_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

#define AMP_MLF_NEED(cond) do { if (!(cond)) { return #cond; } } while (0)

struct amp_mlf_match {
    const ggml_tensor * qk = nullptr, * rq = nullptr, * q = nullptr, * ka = nullptr, * nrm = nullptr, * mul = nullptr, * rk = nullptr, * k = nullptr, * set = nullptr;
    int end = 0;
    bool ka_done = false; // the product that makes the latent K ran before node i, together with one of Q's on the same input
};

// nullptr = everything fits, otherwise what does not
static const char * amp_mlf_find(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, amp_mlf_match & m) {
    static const ggml_op want[9] = { GGML_OP_MUL_MAT, GGML_OP_ROPE, GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CONCAT, GGML_OP_SET_ROWS };
    const ggml_tensor ** slot[9] = { &m.qk, &m.rq, &m.q, &m.ka, &m.nrm, &m.mul, &m.rk, &m.k, &m.set };
    std::vector<int>     idx;
    std::vector<ggml_op> ops;
    std::vector<const ggml_tensor *> in;
    int outs[2] = { -1, -1 };
    int s = 0, j = i;
    for (; s < 9 && j < cgraph->n_nodes; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (amp_mlf_noop(t)) {
            bool inside = false;
            for (const ggml_tensor * o : in) {
                inside |= t->src[0] == o;
            }
            if (!inside) {
                continue; // a view of something the launch only reads, or of the cache
            }
        } else {
            if (s == 3 && t->op == GGML_OP_RMS_NORM) {
                m.ka = t->src[0];
                while (amp_mlf_noop(m.ka) && m.ka->src[0] != nullptr) {
                    m.ka = m.ka->src[0];
                }
                m.ka_done = true;
                ++s;
            }
            AMP_MLF_NEED(t->op == want[s]);
            *slot[s] = t;
            if (s == 2 || s == 8) {
                outs[s == 8] = j;
            }
            ++s;
        }
        in.push_back(t);
        idx.push_back(j);
        ops.push_back(t->op);
    }
    AMP_MLF_NEED(s == 9);
    m.end = j;
    AMP_MLF_NEED(ggml_can_fuse_subgraph_ext(cgraph, idx.data(), (int) idx.size(), ops.data(), outs, 2));

    const ggml_tensor * wb = m.qk->src[0], * y = m.qk->src[1];
    AMP_MLF_NEED(amp_mlf_weight(ctx, wb, GGML_TYPE_Q8_0) && m.qk->src[2] == nullptr);
    const int64_t no = wb->ne[0], L = wb->ne[1], H = wb->ne[2], R = m.ka->ne[0] - L, n = y->ne[1];
    AMP_MLF_NEED(no >= 32 && no <= 256 && no % 32 == 0 && L >= 16 && L <= 2048 && L % 16 == 0 && R >= 2 && R <= 64 && R % 4 == 0 && H >= 1 && H <= 256);
    AMP_MLF_NEED(n >= 1 && n <= AMP_MLF_U && wb->ne[3] == 1);
    AMP_MLF_NEED(m.ka->type == GGML_TYPE_F32 && m.ka->ne[1] == n && ggml_nrows(m.ka) == n && m.ka->nb[0] == sizeof(float) && (m.ka->nb[1] | (uintptr_t) m.ka->data) % 16 == 0);
    AMP_MLF_NEED(y->type == GGML_TYPE_F32 && y->ne[2] == H && y->ne[3] == 1 && y->nb[0] == sizeof(float) && (y->nb[1] | y->nb[2] | (uintptr_t) y->data) % 16 == 0);
    if (!m.ka_done) {
        const ggml_tensor * wa = m.ka->src[0], * x = m.ka->src[1];
        AMP_MLF_NEED(amp_mlf_weight(ctx, wa, GGML_TYPE_Q8_0) && m.ka->src[2] == nullptr && wa->ne[0] % 32 == 0 && wa->ne[2] == 1 && wa->ne[3] == 1);
        AMP_MLF_NEED(x->type == GGML_TYPE_F32 && x->ne[1] == n && ggml_nrows(x) == n && x->nb[0] == sizeof(float) && (x->nb[1] | (uintptr_t) x->data) % 16 == 0);
    }

    // Q: [L from K_B | R rotated] per head and token
    const ggml_tensor * qp = m.rq->src[0];
    AMP_MLF_NEED(ggml_get_op_params_i32(m.q, 0) == 0 && m.q->type == GGML_TYPE_F32 && ggml_is_contiguous(m.q) && m.q->ne[0] == L + R && m.q->ne[1] == H && m.q->ne[2] == n && m.q->ne[3] == 1);
    AMP_MLF_NEED(amp_mlf_is(m.q->src[0], m.qk, 0) && m.q->src[0]->ne[0] == L && m.q->src[0]->nb[1] == m.qk->nb[2] && m.q->src[0]->nb[2] == m.qk->nb[1] && m.q->src[1] == m.rq);
    AMP_MLF_NEED(qp->type == GGML_TYPE_F32 && qp->ne[0] == R && qp->ne[1] == H && qp->ne[2] == n && qp->ne[3] == 1 && qp->nb[0] == sizeof(float) &&
            (qp->nb[1] | qp->nb[2] | (uintptr_t) qp->data) % 8 == 0);

    // K: L values with a norm, R rotated
    const ggml_tensor * gamma = m.mul->src[1], * kp = m.rk->src[0];
    AMP_MLF_NEED(amp_mlf_is(m.nrm->src[0], m.ka, 0) && m.nrm->src[0]->ne[0] == L && ggml_nelements(m.nrm) == L*n && m.nrm->src[0]->nb[1] == m.ka->nb[1]);
    AMP_MLF_NEED(m.mul->src[0] == m.nrm && gamma->type == GGML_TYPE_F32 && ggml_nelements(gamma) == L && ggml_is_contiguous(gamma) && (uintptr_t) gamma->data % 16 == 0);
    AMP_MLF_NEED(amp_mlf_is(kp, m.ka, L*sizeof(float)) && kp->ne[0] == R && kp->ne[1] == 1 && kp->ne[2] == n && kp->nb[2] == m.ka->nb[1]);
    AMP_MLF_NEED(ggml_get_op_params_i32(m.k, 0) == 0 && amp_mlf_is(m.k->src[0], m.mul, 0) && m.k->src[0]->ne[0] == L && ggml_nelements(m.k->src[0]) == L*n && m.k->src[1] == m.rk);

    // both rotations: one angle a pair (2i, 2i + 1)
    const int32_t * op = (const int32_t *) m.rq->op_params;
    const ggml_tensor * pos = m.rq->src[1];
    AMP_MLF_NEED(memcmp(m.rq->op_params, m.rk->op_params, sizeof(m.rq->op_params)) == 0 && pos == m.rk->src[1] && m.rq->src[2] == m.rk->src[2]);
    AMP_MLF_NEED(op[2] == GGML_ROPE_TYPE_NORMAL && op[1] == R && op[15] == 0 && pos->type == GGML_TYPE_I32 && ggml_nelements(pos) == n &&
            (m.rq->src[2] == nullptr || m.rq->src[2]->type == GGML_TYPE_F32));

    // the cache row
    const ggml_tensor * c = m.set, * ix = m.set->src[1];
    AMP_MLF_NEED(amp_mlf_is(c->src[0], m.k, 0) && ggml_nelements(c->src[0]) == (L + R)*n && c->src[0]->ne[0] == L + R && c->type == GGML_TYPE_F16 && c->ne[0] == L + R && c->ne[2] == 1 && c->ne[3] == 1);
    AMP_MLF_NEED(c->nb[0] == sizeof(half) && (c->nb[1] | (uintptr_t) c->data) % 8 == 0 && ix->type == GGML_TYPE_I64 && ggml_nelements(ix) == n && !ggml_cuda_set_rows_is_sj_kvarn_rot(c));
    for (int p = 0; p < GGML_MAX_OP_PARAMS/(int) sizeof(int32_t); ++p) {
        AMP_MLF_NEED(ggml_get_op_params_i32(c, p) == 0);
    }
    // the blocks read Q's inputs while others already write its row
    AMP_MLF_NEED(!amp_mlf_overlap(m.q, y) && !amp_mlf_overlap(m.q, qp));
    AMP_MLF_NEED(!amp_mlf_overlap(m.q, m.ka_done ? m.ka : m.ka->src[1]) && !amp_mlf_overlap(m.q, pos) && !amp_mlf_overlap(m.q, ix));
    return nullptr;
}

int ggml_cuda_amp_mla_front_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (amp_mlf_mode() == 0 || mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_Q8_0 || mm->src[0]->ne[2] < 2 || mm->src[1]->ne[1] > AMP_MLF_U || mm->src[0]->ne[1] <= mm->src[0]->ne[0]) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc) || cc < 800 || cc >= 890 || ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    amp_mlf_match m;
    const char * why = amp_mlf_find(ctx, cgraph, i, m);
    if (why != nullptr) {
        static std::atomic<int> told{0};
        if (amp_mlf_mode() > 1 && told.fetch_add(1) < 8) {
            GGML_LOG_WARN("[AMP_MLA_FRONT] not taken at %s (%d rows): %s\n", mm->name, (int) mm->src[1]->ne[1], why);
        }
        return 0;
    }
    const ggml_tensor * wb = m.qk->src[0], * y = m.qk->src[1], * qp = m.rq->src[0];
    amp_mlf_args a{};
    a.no = (int) wb->ne[0];
    a.L  = (int) wb->ne[1];
    a.H  = (int) wb->ne[2];
    a.R  = (int) m.ka->ne[0] - a.L;
    a.n  = (int) y->ne[1];
    a.wb      = (const char *) wb->data;
    a.wb_row  = wb->nb[1];
    a.wb_head = wb->nb[2];
    a.q       = (const char *) y->data;
    a.q_head  = y->nb[2];
    a.q_tok   = y->nb[1];
    a.qr      = (const char *) qp->data;
    a.qr_head = qp->nb[1];
    a.qr_tok  = qp->nb[2];
    a.dst       = (float *) m.q->data;
    a.cache     = (char *) m.set->data;
    a.cache_row = m.set->nb[1];
    a.idx       = (const int64_t *) m.set->src[1]->data;
    a.gamma     = (const float *) m.mul->src[1]->data;
    memcpy(&a.eps, m.nrm->op_params, sizeof(float));

    const int32_t * op = (const int32_t *) m.rq->op_params;
    a.rope.n_dims       = op[1];
    a.rope.pos          = (const int32_t *) m.rq->src[1]->data;
    a.rope.freq_factors = m.rq->src[2] ? (const float *) m.rq->src[2]->data : nullptr;
    memcpy(&a.rope.freq_base,   op + 5, sizeof(float));
    memcpy(&a.rope.freq_scale,  op + 6, sizeof(float));
    memcpy(&a.rope.ext_factor,  op + 7, sizeof(float));
    memcpy(&a.rope.attn_factor, op + 8, sizeof(float));
    float beta_fast, beta_slow, corr[2];
    memcpy(&beta_fast, op + 9,  sizeof(float));
    memcpy(&beta_slow, op + 10, sizeof(float));
    ggml_rope_yarn_corr_dims(op[1], op[4], a.rope.freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(m.rq), corr);
    a.rope.corr_low  = corr[0];
    a.rope.corr_high = corr[1];
    a.theta_scale    = powf(a.rope.freq_base, -2.0f/a.rope.n_dims);

    ggml_cuda_pool_alloc<float> raw(ctx.pool());
    if (m.ka_done) {
        a.blk_a   = 1;
        a.raw     = (float *) m.ka->data;
        a.raw_tok = m.ka->nb[1]/sizeof(float);
    } else {
        const ggml_tensor * wa = m.ka->src[0], * x = m.ka->src[1];
        a.K       = (int) wa->ne[0];
        a.wa      = (const char *) wa->data;
        a.wa_row  = wa->nb[1];
        a.x       = (const char *) x->data;
        a.x_tok   = x->nb[1];
        a.blk_a   = (a.L + a.R)/AMP_MLF_NR;
        a.count   = ggml_cuda_amp_attn_counters(ctx);
        a.raw     = raw.alloc((size_t) a.n*(a.L + a.R));
        a.raw_tok = a.L + a.R;
    }
    a.blk_r = a.n;
    const ggml_cuda_kernel_launch_params lp(dim3(a.blk_a + a.blk_r + a.H*(a.L/(AMP_MLF_W*AMP_MLF_NR)), 1, 1), dim3(32, AMP_MLF_W, 1), 0, ctx.stream());
    if (a.n == 1) {
        ggml_cuda_kernel_launch(amp_mla_front_kernel<1>, lp, a);
    } else if (a.n == 2) {
        ggml_cuda_kernel_launch(amp_mla_front_kernel<2>, lp, a);
    } else if (a.n <= 4) {
        ggml_cuda_kernel_launch(amp_mla_front_kernel<4>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_mla_front_kernel<8>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (!logged[m.ka_done].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MLA_FRONT] Q and the cache row of a latent KV head in one launch%s (%d heads, %d + %d channels, first: %s, %d row(s)); GGML_CUDA_AMP_MLA_FRONT=0 turns it off\n",
                m.ka_done ? " behind the product of the latent K" : "", a.H, a.L, a.R, mm->name, a.n);
    }
    return m.end - i - 1;
}

struct amp_mlb_args {
    const char *  wb;              // V_B: [L, no, H]
    size_t        wb_row, wb_head;
    const float * x;               // [L, H, users], no gaps
    float *       dst;             // [no, H, users]
    int           L, no, H, n;
};

// four rows of one head of V_B a warp, times every user's result of that head
template <int U>
__launch_bounds__(32*AMP_MLF_W)
static __global__ void amp_mla_back_kernel(const amp_mlb_args a) {
    const int  lane = threadIdx.x, per = a.no/(AMP_MLF_W*AMP_MLF_NR);
    const int  head = blockIdx.x/per, row = (blockIdx.x % per)*(AMP_MLF_W*AMP_MLF_NR) + threadIdx.y*AMP_MLF_NR;
    const amp_q8_0f::lane L = amp_q8_0f::mk_lane(lane);
    const char * p = a.wb + head*a.wb_head + row*a.wb_row;
    float s[U][AMP_MLF_NR] = {};
    for (int k = lane >> 2; k < a.L/32; k += 8) {
        amp_q8_0f::hot w[AMP_MLF_NR];
#pragma unroll
        for (int r = 0; r < AMP_MLF_NR; ++r) {
            amp_q8_0f::load(w[r], p + r*a.wb_row + (size_t) k*amp_q8_0f::bs, L);
        }
#pragma unroll
        for (int t = 0; t < U; ++t) {
            if (U > 1 && t >= a.n) {
                break;
            }
            const amp_q8_0f::act y = amp_q8_0f::load_act((const char *) (a.x + ((size_t) t*a.H + head)*a.L), 0, k, L);
#pragma unroll
            for (int r = 0; r < AMP_MLF_NR; ++r) {
                s[t][r] += amp_q8_0f::dot(w[r], y, L, p + r*a.wb_row + (size_t) k*amp_q8_0f::bs);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < U; ++t) {
        if (U > 1 && t >= a.n) {
            break;
        }
        const float v = amp_mlf_sum4(s[t], lane);
        if (lane < AMP_MLF_NR) {
            a.dst[((size_t) t*a.H + head)*a.no + row + lane] = v;
        }
    }
}

static int amp_mlb_mode() {
    static const int m = [] { const char * e = getenv("GGML_CUDA_AMP_MLA_BACK"); return e && *e ? atoi(e) : 0; }();
    return m;
}

// attention [L, H, 1, users] -> permuted [L, 1, H, users] -> times V_B [no, 1, H, users] -> permuted and copied [no, H, 1, users]
// node i is the attention, or the product when another kernel has computed the attention (then mm = node i at the start)
static const char * amp_mlb_find(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const ggml_tensor *& mm, const ggml_tensor *& cont, int & end) {
    const ggml_tensor * fa = cgraph->nodes[i];
    const bool late = fa->op == GGML_OP_MUL_MAT;
    AMP_MLF_NEED(late || ggml_cuda_amp_attn_mla_fits(ctx.device, fa));
    std::vector<int>     idx = { i };
    std::vector<ggml_op> ops = { fa->op };
    const ggml_tensor * last = fa;
    mm = late ? fa : nullptr;
    cont = nullptr;
    int j = i + 1;
    for (; j < cgraph->n_nodes && cont == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (amp_mlf_noop(t) && t->src[0] != last) {
            continue;
        }
        AMP_MLF_NEED(t->src[mm == nullptr && t->op == GGML_OP_MUL_MAT ? 1 : 0] == last);
        if (t->op == GGML_OP_MUL_MAT && mm == nullptr) {
            mm = t;
        } else if (t->op == GGML_OP_CONT && mm != nullptr) {
            cont = t;
        } else {
            AMP_MLF_NEED(amp_mlf_noop(t));
        }
        last = t;
        idx.push_back(j);
        ops.push_back(t->op);
    }
    AMP_MLF_NEED(cont != nullptr);
    end = j;
    const int out = idx.back();
    AMP_MLF_NEED(ggml_can_fuse_subgraph_ext(cgraph, idx.data(), (int) idx.size(), ops.data(), &out, 1));
    const ggml_tensor * w = mm->src[0], * x = mm->src[1], * y = cont->src[0];
    const int64_t no = w->ne[1], L = x->ne[0], H = x->ne[2], n = x->ne[3];
    AMP_MLF_NEED(amp_mlf_weight(ctx, w, GGML_TYPE_Q8_0) && mm->src[2] == nullptr && n <= AMP_MLF_U);
    AMP_MLF_NEED(w->ne[0] == L && w->ne[2] == H && w->ne[3] == 1 && L % 32 == 0 && no >= 16 && no % 16 == 0);
    AMP_MLF_NEED(x->type == GGML_TYPE_F32 && x->ne[1] == 1 && x->nb[0] == sizeof(float) && x->nb[2] == L*sizeof(float) && (n == 1 || x->nb[3] == L*H*sizeof(float)) && (uintptr_t) x->data % 16 == 0);
    AMP_MLF_NEED(late || (amp_mlf_is(x, fa, 0) && fa->ne[0] == L && fa->ne[1] == H && fa->ne[2] == 1 && fa->ne[3] == n));
    AMP_MLF_NEED(y->type == GGML_TYPE_F32 && amp_mlf_is(y, mm, 0) && y->ne[0] == no && y->ne[1] == H && y->ne[2] == 1 && y->ne[3] == n && y->nb[1] == mm->nb[2] && y->nb[3] == mm->nb[3]);
    AMP_MLF_NEED(cont->type == GGML_TYPE_F32 && ggml_is_contiguous(cont) && ggml_nelements(cont) == no*H*n);
    AMP_MLF_NEED(!late || !amp_mlf_overlap(cont, x)); // the blocks write the row while others still read
    return nullptr;
}

// keeps what the product reads until its row is written, see the overlap above
void ggml_cuda_amp_mla_back_keep(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (amp_mlb_mode() == 0) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * mm = cgraph->nodes[i];
        if (mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_Q8_0 || mm->src[0]->ne[2] < 2 || mm->src[1]->ne[1] != 1 || mm->src[1]->ne[3] > AMP_MLF_U) {
            continue;
        }
        for (int j = i + 1; j < cgraph->n_nodes && j < i + 5; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            const ggml_tensor * root = t->src[0];
            while (root != nullptr && root != mm && amp_mlf_noop(root)) {
                root = root->src[0];
            }
            if (t->op == GGML_OP_CONT && root == mm) {
                ggml_tensor * x = mm->src[1];
                params->add_alloc_dep(params->user_data, x->view_src != nullptr ? x->view_src : x, t);
                break;
            }
        }
    }
}

int ggml_cuda_amp_mla_back_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * fa = cgraph->nodes[i];
    const bool late = fa->op == GGML_OP_MUL_MAT;
    if (amp_mlb_mode() == 0 || ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty() ||
            (late ? fa->src[0]->type != GGML_TYPE_Q8_0 || fa->src[0]->ne[2] < 2 || fa->src[1]->ne[1] != 1 || fa->src[0]->ne[1] >= fa->src[0]->ne[0] :
                    fa->src[0]->ne[1] != 1 || fa->src[1]->ne[2] != 1 || fa->src[1]->ne[0] == fa->src[2]->ne[0])) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc) || cc < 800 || cc >= 890) {
        return 0;
    }
    const ggml_tensor * mm, * cont;
    int end = 0;
    const char * why = amp_mlb_find(ctx, cgraph, i, mm, cont, end);
    if (why != nullptr) {
        static std::atomic<int> told{0};
        if (amp_mlb_mode() > 1 && told.fetch_add(1) < 8) {
            GGML_LOG_WARN("[AMP_MLA_BACK] not taken at %s: %s\n", fa->name, why);
        }
        return 0;
    }
    amp_mlb_args a{};
    a.L  = (int) mm->src[1]->ne[0];
    a.H  = (int) mm->src[1]->ne[2];
    a.n  = (int) mm->src[1]->ne[3];
    a.no = (int) mm->src[0]->ne[1];
    a.wb      = (const char *) mm->src[0]->data;
    a.wb_row  = mm->src[0]->nb[1];
    a.wb_head = mm->src[0]->nb[2];
    ggml_cuda_pool_alloc<float> att(ctx.pool()); // the copy may lie where the graph has the attention's result
    a.x   = (const float *) mm->src[1]->data;
    a.dst = (float *) cont->data;
    if (!late) {
        a.x = att.alloc((size_t) a.n*a.H*a.L);
        ggml_cuda_amp_attn_mla_run(ctx, fa, att.get());
    }
    const ggml_cuda_kernel_launch_params lp(dim3(a.H*(a.no/(AMP_MLF_W*AMP_MLF_NR)), 1, 1), dim3(32, AMP_MLF_W, 1), 0, ctx.stream());
    if (a.n == 1) {
        ggml_cuda_kernel_launch(amp_mla_back_kernel<1>, lp, a);
    } else if (a.n == 2) {
        ggml_cuda_kernel_launch(amp_mla_back_kernel<2>, lp, a);
    } else if (a.n <= 4) {
        ggml_cuda_kernel_launch(amp_mla_back_kernel<4>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_mla_back_kernel<8>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (!logged[late].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MLA_BACK] per-head product behind %s attention of a latent KV head, straight into its row (%d heads, %d of %d channels, %d user(s)); GGML_CUDA_AMP_MLA_BACK=0 turns it off\n",
                late ? "the generic" : "the one-launch", a.H, a.no, a.L, a.n);
    }
    return end - i - 1;
}
