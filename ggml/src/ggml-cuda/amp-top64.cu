// amp-top64.cuh: two launches. The first takes the maximum of every group of 128 neighbours. The K-th highest of those maxima is never above the K-th highest
// value of the row, so the second has to look only at the groups whose maximum reaches it (about K of 2,048), and few of their values reach it as well: they are
// put in order by counting, without a sort. One block a row does all of that.
// Nothing is dropped by chance: every value that reaches the threshold is looked at, also when thousands tie there, and the order is total (value, then the lower
// id). The buffer cannot run over: a step starts with at most TOP64_KEEP entries and adds at most TOP64_STEP a thread; above TOP64_KEEP the best K so far stay.
#include "amp-top64.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <climits>
#include <cmath>

static constexpr int      TOP64_BLOCK  = 256;
static constexpr int      TOP64_GROUPS = 2048;                   // most groups a row is cut into
static constexpr int      TOP64_KEEP   = 1024;                   // more entries than this are cut down to K before the next step
static constexpr int      TOP64_STEP   = 8;                      // values a thread looks at in one step
static constexpr int      TOP64_CAP    = TOP64_KEEP + TOP64_STEP*TOP64_BLOCK;
static constexpr uint32_t TOP64_BAD    = 0xffffffffu;            // a group with NaN or +INF

// order-preserving key: -INF 0x007fffff, both zeros 0x80000000; bad values are found by their bits (fast math must not drop the test)
static __device__ __forceinline__ uint32_t top64_key(const float v, bool & bad) {
    const uint32_t u = __float_as_uint(v);
    const uint32_t m = u & 0x7fffffffu;
    bad = bad || m > 0x7f800000u || u == 0x7f800000u;
    return m == 0u ? 0x80000000u : (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct top64_bans {
    int cnt;
    int lo;
    int hi;
};

static __device__ __forceinline__ top64_bans top64_load_bans(const ggml_blf_batch_params & p, const int r, int32_t * s_bans) {
    top64_bans b = { p.rows[r].ban_cnt, INT_MAX, INT_MIN };
    if (b.cnt > 0) {
        if ((int) threadIdx.x < b.cnt) {
            s_bans[threadIdx.x] = p.bans[p.rows[r].ban_off + threadIdx.x];
        }
        __syncthreads();
        for (int i = 0; i < b.cnt; ++i) {
            b.lo = min(b.lo, (int) s_bans[i]);
            b.hi = max(b.hi, (int) s_bans[i]);
        }
    }
    return b;
}

static __device__ __forceinline__ bool top64_banned(const int id, const top64_bans & b, const int32_t * s_bans) {
    if (id < b.lo || id > b.hi) {
        return false;
    }
    for (int i = 0; i < b.cnt; ++i) {
        if (s_bans[i] == id) {
            return true;
        }
    }
    return false;
}

// one warp a group
static __global__ void __launch_bounds__(TOP64_BLOCK) k_amp_top64_max(
        const float * __restrict__ logits, const int64_t n_vocab, const ggml_blf_batch_params p, const int gs, const int ng, uint32_t * __restrict__ gmax) {
    const int r    = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x*(TOP64_BLOCK/32) + (threadIdx.x >> 5);

    __shared__ int32_t s_bans[GGML_BLF_MAX_BANS];
    const top64_bans b = top64_load_bans(p, r, s_bans);
    if (g >= ng) {
        return;
    }
    const float * row = logits + (int64_t) p.rows[r].src_row*n_vocab;
    const int     beg = g*gs;
    const int     end = min(beg + gs, (int) n_vocab);
    uint32_t m   = 0;
    bool     bad = false;
    for (int i = beg + lane; i < end; i += 32) {
        const float v = b.cnt > 0 && top64_banned(i, b, s_bans) ? -INFINITY : row[i];
        m = max(m, top64_key(v, bad));
    }
    if (bad) {
        m = TOP64_BAD;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = max(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    if (lane == 0) {
        gmax[r*TOP64_GROUPS + g] = m;
    }
}

static __device__ __forceinline__ bool top64_better(const uint32_t ka, const int32_t ia, const uint32_t kb, const int32_t ib) {
    return ka > kb || (ka == kb && ia < ib);
}

static __global__ void __launch_bounds__(TOP64_BLOCK, 1) k_amp_top64_pick(
        const float * __restrict__ logits, const int64_t n_vocab, const ggml_blf_batch_params p, const int gshift, const int ng,
        const uint32_t * __restrict__ gmax, uint8_t * __restrict__ out) {
    const int r   = blockIdx.x;
    const int tid = threadIdx.x;
    const int K   = p.rows[r].top_k;
    const int gs  = 1 << gshift;

    uint8_t          * rowb = out + (size_t) r*(sizeof(ggml_blf_row_hdr) + (size_t) p.out_cap*(sizeof(int32_t) + sizeof(float)));
    ggml_blf_row_hdr * hdr  = (ggml_blf_row_hdr *) rowb;
    int32_t          * o_id = (int32_t *) (rowb + sizeof(ggml_blf_row_hdr));
    float            * o_v  = (float *) (o_id + p.out_cap);

    __shared__ uint32_t s_key[TOP64_CAP];
    __shared__ int32_t  s_idx[TOP64_CAP];
    __shared__ uint32_t s_tkey[GGML_BLF_CAP_SMALL];
    __shared__ int32_t  s_tidx[GGML_BLF_CAP_SMALL];
    __shared__ uint16_t s_grp[TOP64_GROUPS];
    __shared__ int32_t  s_bans[GGML_BLF_MAX_BANS];
    __shared__ int      s_ng;
    __shared__ int      s_n;

    if (tid == 0) {
        s_ng = 0;
        s_n  = 0;
    }
    const top64_bans b = top64_load_bans(p, r, s_bans);

    constexpr int GPT = TOP64_GROUPS/TOP64_BLOCK;
    uint32_t m[GPT];
    bool bad = false;
#pragma unroll
    for (int j = 0; j < GPT; ++j) {
        const int g = tid + j*TOP64_BLOCK;
        m[j] = g < ng ? gmax[r*TOP64_GROUPS + g] : 0u;
    }
#pragma unroll
    for (int j = 0; j < GPT; ++j) {
        bad = bad || m[j] == TOP64_BAD;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) {
            hdr->count     = -1;
            hdr->flags     = GGML_BLF_FLAG_FALLBACK;
            hdr->max_logit = -INFINITY;
            hdr->cap       = p.out_cap;
        }
        return;
    }

    // tau: the upper bits of the K-th highest maximum, lower bits zero (at most 1/512 of the value below it): at least K groups reach it
    uint32_t tau = 0;
    for (int bit = 31; bit >= 14; --bit) {
        const uint32_t t = tau | (1u << bit);
        int c = 0;
#pragma unroll
        for (int j = 0; j < GPT; ++j) {
            c += m[j] >= t;
        }
        const int n = __syncthreads_count(c & 1) + 2*__syncthreads_count(c & 2) + 4*__syncthreads_count(c & 4) + 8*__syncthreads_count(c & 8);
        if (n >= K) {
            tau = t;
        }
    }
#pragma unroll
    for (int j = 0; j < GPT; ++j) {
        const int g = tid + j*TOP64_BLOCK;
        if (g < ng && m[j] >= tau) {
            s_grp[atomicAdd(&s_ng, 1)] = (uint16_t) g;
        }
    }
    __syncthreads();

    const float * row  = logits + (int64_t) p.rows[r].src_row*n_vocab;
    const int     n_el = s_ng << gshift;

    // the gate: at first everything that reaches tau, after a cut only what is better than the K-th entry so far
    uint32_t gk = tau;
    int32_t  gi = INT_MAX;
    for (int base = 0; base < n_el; base += TOP64_STEP*TOP64_BLOCK) {
        int      id[TOP64_STEP];
        uint32_t k [TOP64_STEP];
#pragma unroll
        for (int u = 0; u < TOP64_STEP; ++u) {
            const int e = base + tid + u*TOP64_BLOCK;
            id[u] = e < n_el ? ((int) s_grp[e >> gshift] << gshift) + (e & (gs - 1)) : INT_MAX;
        }
#pragma unroll
        for (int u = 0; u < TOP64_STEP; ++u) {
            const bool ok = id[u] < (int) n_vocab;
            const float v = ok ? row[id[u]] : -INFINITY;
            bool nf = false;
            k[u] = !ok ? 0u : b.cnt > 0 && top64_banned(id[u], b, s_bans) ? 0x007fffffu : top64_key(v, nf);
        }
#pragma unroll
        for (int u = 0; u < TOP64_STEP; ++u) {
            if (k[u] != 0u && top64_better(k[u], id[u], gk, gi)) {
                const int at = atomicAdd(&s_n, 1);
                s_key[at] = k[u];
                s_idx[at] = id[u];
            }
        }
        __syncthreads();
        const int  n    = s_n;
        const bool last = base + TOP64_STEP*TOP64_BLOCK >= n_el;
        __syncthreads();
        if (!last && n <= TOP64_KEEP) {
            continue;
        }
        // the place of an entry = the number of better ones; places from K on are dropped
        for (int i = tid; i < n; i += TOP64_BLOCK) {
            const uint32_t ki = s_key[i];
            const int32_t  ii = s_idx[i];
            int at = 0;
            for (int j = 0; j < n && at < K; ++j) {
                at += top64_better(s_key[j], s_idx[j], ki, ii);
            }
            if (at < K) {
                s_tkey[at] = ki;
                s_tidx[at] = ii;
            }
        }
        __syncthreads();
        if (!last) {
            if (tid < K) {
                s_key[tid] = s_tkey[tid];
                s_idx[tid] = s_tidx[tid];
            }
            if (tid == 0) {
                s_n = K;
            }
            gk = s_tkey[K - 1];
            gi = s_tidx[K - 1];
            __syncthreads();
        }
    }

    if (tid < K) {
        const int   id = s_tidx[tid];
        const float v  = s_tkey[tid] == 0x007fffffu ? -INFINITY : row[id];
        o_id[tid] = id;
        o_v [tid] = v;
        if (tid == 0) {
            hdr->count     = K;
            hdr->flags     = GGML_BLF_FLAG_SORTED_DESC | GGML_BLF_FLAG_TOP_K_DONE;
            hdr->max_logit = v;
            hdr->cap       = p.out_cap;
        }
    }
}

static int top64_group_shift(const int64_t n_vocab) {
    int s = 7;
    while (((n_vocab + (1ll << s) - 1) >> s) > TOP64_GROUPS) {
        ++s;
    }
    return s;
}

bool ggml_cuda_amp_top64_fits(const int64_t n_vocab, const ggml_blf_batch_params * params) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_TOP64");
        return e && *e && atoi(e) != 0;
    }();
    if (!on || n_vocab > INT_MAX/2) {
        return false;
    }
    const int s = top64_group_shift(n_vocab);
    int k = 0;
    for (int r = 0; r < params->n_rows; ++r) {
        const ggml_blf_row_req & q = params->rows[r];
        if (q.mode != GGML_BLF_MODE_TOP_K || q.top_k <= 0 || q.top_k > GGML_BLF_CAP_SMALL) {
            return false;
        }
        k = std::max(k, (int) q.top_k);
    }
    return ((n_vocab + (1ll << s) - 1) >> s) >= 2*k;
}

size_t ggml_cuda_amp_top64_ws_bytes(const int n_rows) {
    return (size_t) n_rows*TOP64_GROUPS*sizeof(uint32_t);
}

void ggml_cuda_amp_top64_launch(const float * logits, const int64_t n_vocab, const ggml_blf_batch_params & params, void * ws, uint8_t * out, cudaStream_t stream) {
    const int s  = top64_group_shift(n_vocab);
    const int ng = (int) ((n_vocab + (1ll << s) - 1) >> s);
    k_amp_top64_max<<<dim3((ng + TOP64_BLOCK/32 - 1)/(TOP64_BLOCK/32), params.n_rows), TOP64_BLOCK, 0, stream>>>(logits, n_vocab, params, 1 << s, ng, (uint32_t *) ws);
    k_amp_top64_pick<<<params.n_rows, TOP64_BLOCK, 0, stream>>>(logits, n_vocab, params, s, ng, (const uint32_t *) ws, out);
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("[AMP_TOP64] top %d of %lld values by group maxima, %d rows (GGML_CUDA_AMP_TOP64=0 = the tile sorts)\n",
                (int) params.rows[0].top_k, (long long) n_vocab, (int) params.n_rows);
    }
}
