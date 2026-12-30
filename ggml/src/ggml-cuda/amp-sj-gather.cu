// See amp-sj-gather.cuh
#include "amp-sj-gather.cuh"
#include "amp-sj-kernel.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "q8p.cuh"

#include <atomic>

static constexpr int AMP_SJ_PART_RD     = 256; // channels of a record
static constexpr int AMP_SJ_PART_G      = 128; // its cells
static constexpr int AMP_SJ_PART_STRIPS = AMP_SJ_PART_G/16;

struct amp_sj_part_args {
    ggml_cuda_kv_tier_strips tier;
    const int32_t *          desc;
    int                      first, heads;
    char *                   to;        // records
    int32_t *                desc_to;
    half2 *                  k;         // rows
    half2 *                  v;
    int                      from, rows;
    bool                     halves;
};

static __device__ __forceinline__ int amp_sj_part_record(const int32_t * desc, const int g) {
    return desc[GGML_SJKVARN_DESC_TABLE] ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
}

// a block has one record of one head, a warp a strip of 16 cells: 2048 bytes of K and of V, 4 loads of 16 bytes a lane
static __global__ void amp_sj_part_gather_kernel(const amp_sj_part_args a) {
    constexpr int RD = AMP_SJ_PART_RD, G = AMP_SJ_PART_G;
    const int lane = threadIdx.x, l = threadIdx.y, g = blockIdx.x, head = blockIdx.y;
    if (g == 0 && head == 0) {
        const int t = l*32 + lane;
        if (t < GGML_SJKVARN_DESC_N_ENTRIES) { // group g is record g
            a.desc_to[t] = t == GGML_SJKVARN_DESC_TABLE ? 0 : t == GGML_SJKVARN_DESC_HKV ? a.heads : a.desc[t];
        }
    }
    if ((g + 1)*G > a.desc[GGML_SJKVARN_DESC_B] - a.desc[GGML_SJKVARN_DESC_S]) {
        return;
    }
    const int    r    = amp_sj_part_record(a.desc, g);
    const size_t size = a.desc[GGML_SJKVARN_DESC_RECBYTES];
    const amp_sj_layout<RD> at(G);
    const amp_sj_home<RD> home(a.tier, a.first + head, size, size*a.desc[GGML_SJKVARN_DESC_HKV], true);
    const typename amp_sj_home<RD>::strip s = home.find(at, r, l, AMP_SJ_PART_STRIPS, lane == 0);

    char * to = a.to + ((size_t) g*a.heads + head)*size;
    const uint4 * k = (const uint4 *) s.k, * v = (const uint4 *) s.v;
    uint4 * k_to = (uint4 *) (to + l*8*RD), * v_to = (uint4 *) (to + at.v + l*8*RD);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        k_to[32*n + lane] = k[32*n + lane];
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        v_to[32*n + lane] = v[32*n + lane];
    }
    if (lane < 6) { // of the strip's cells: factors of K, scales and zero points of V, 32 bytes each
        const int part = lane >> 1;
        const uint4 * p = (const uint4 *) (s.tok + (part > 0 ? s.dvs : 0) + (part > 1 ? s.dvz : 0));
        ((uint4 *) (to + (part == 0 ? at.k_tok : part == 1 ? at.v_scale : at.v_zero) + 32*l))[lane & 1] = p[lane & 1];
    }
    if (l < 3) { // of the record's channels: scales and zero points of K, scales of V, 512 bytes each
        ((uint4 *) (to + (l == 0 ? at.k_scale : l == 1 ? at.k_zero : at.v_ch)))[lane] = ((const uint4 *) (home.meta + r*home.meta_stride + l*2*RD))[lane];
    }
}

// a block has one strip of one head. The values are those of flash_attn_ext_sj_kvarn_load_tile
static __global__ void amp_sj_part_expand_kernel(const amp_sj_part_args a) {
    constexpr int RD = AMP_SJ_PART_RD, G = AMP_SJ_PART_G, D2 = RD/2, ROWS = 16;
    extern __shared__ half2 tile_k[]; // ROWS x D2, behind them those of V
    half2 * tile_v = tile_k + ROWS*D2;
    const int lane = threadIdx.x, w = threadIdx.y, head = blockIdx.y;
    const int cell = a.from + (int) blockIdx.x*ROWS - a.desc[GGML_SJKVARN_DESC_S], u = cell/ROWS;
    if (cell < 0 || cell + ROWS > a.desc[GGML_SJKVARN_DESC_B] - a.desc[GGML_SJKVARN_DESC_S]) {
        return;
    }
    const int    r    = amp_sj_part_record(a.desc, u/AMP_SJ_PART_STRIPS);
    const size_t size = a.desc[GGML_SJKVARN_DESC_RECBYTES];
    const amp_sj_layout<RD> at(G);
    const amp_sj_home<RD> home(a.tier, a.first + head, size, size*a.desc[GGML_SJKVARN_DESC_HKV], true);
    const typename amp_sj_home<RD>::strip s = home.find(at, r, u%AMP_SJ_PART_STRIPS, AMP_SJ_PART_STRIPS, w == 0 && lane == 0);
    const char * meta = home.meta + r*home.meta_stride, * vs_at = s.tok + s.dvs, * vz_at = vs_at + s.dvz;

    const int  row_k = lane >> 2, row_v = 2*(lane & 3);
    const half2 tok[2] = { __half2half2(((const half *) s.tok)[row_k]), __half2half2(((const half *) s.tok)[row_k + 8]) };
    half2 vs[2], vz[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        vs[i] = *(const half2 *) (vs_at + 2*(row_v + 8*i));
        vz[i] = *(const half2 *) (vz_at + 2*(row_v + 8*i));
    }
#pragma unroll
    for (int c = w; c < RD/16; c += 8) { // 16 channels
        const int   moff = 2*((lane & 3)*(RD/4) + c*4);
        const uint2 us = *(const uint2 *) (meta + moff), uz = *(const uint2 *) (meta + 2*RD + moff);
        half2 ks[2], kz[2], q[4];
        memcpy(ks, &us, 8);
        memcpy(kz, &uz, 8);
        fattn_sj_kvarn_decode_word(((const uint32_t *) s.k)[c*32 + lane], q);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            tile_k[(row_k + (n & 1)*8)*D2 + c*8 + (n >> 1)*4 + (lane & 3)] = __hmul2(__hfma2(q[n], ks[n >> 1], kz[n >> 1]), tok[n & 1]);
        }
        const half2 ch = *(const half2 *) (meta + 4*RD + 2*((lane >> 2)*(RD/8) + c*2));
        const half2 vch[2] = { __low2half2(ch), __high2half2(ch) };
        fattn_sj_kvarn_decode_word(((const uint32_t *) s.v)[c*32 + lane], q);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const half2 x = __hmul2(__hfma2(q[n], vs[n >> 1], vz[n >> 1]), vch[n & 1]);
            const int   d = c*16 + (lane >> 2) + (n & 1)*8;
            half * h = (half *) (tile_v + (row_v + (n >> 1)*8)*D2 + d/2) + (d & 1);
            h[0]    = __low2half(x);
            h[2*D2] = __high2half(x);
        }
    }
    __syncthreads();
    const int    row = 2*w, len = a.halves ? D2/2 : D2; // of a row that is written
    const size_t to  = ((size_t) (a.halves ? 2*head + (lane >= 16) : head)*a.rows + blockIdx.x*ROWS + row)*len + 4*(a.halves ? lane & 15 : lane);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        *(uint4 *) (a.k + to + i*len) = *(const uint4 *) (tile_k + (row + i)*D2 + 4*lane);
        *(uint4 *) (a.v + to + i*len) = *(const uint4 *) (tile_v + (row + i)*D2 + 4*lane);
    }
}

static size_t amp_sj_part_groups(const ggml_cuda_amp_sj_part & c) {
    return ((size_t) c.n_kv + AMP_SJ_PART_G - 1)/AMP_SJ_PART_G;
}

static size_t amp_sj_part_records(const ggml_cuda_amp_sj_part & c, const int n) {
    return amp_sj_part_groups(c)*n*ggml_sj_kvarn_rec_bytes(AMP_SJ_PART_RD, AMP_SJ_PART_G, 4, 4);
}

size_t ggml_cuda_amp_sj_part_bytes(const ggml_cuda_amp_sj_part & c, const int n) {
    return amp_sj_part_records(c, n) + GGML_SJKVARN_DESC_N_ENTRIES*sizeof(int32_t);
}

bool ggml_cuda_amp_sj_part_fits(const ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_part & c) {
    const ggml_tensor * desc = c.desc->view_src ? c.desc->view_src : c.desc;
    return ggml_cuda_kv_tier_prompt_strips() && c.n_kv <= 65535*16 && c.heads <= 65535 && ggml_cuda_q8p_buffer_device(desc->buffer) == ctx.device &&
        ggml_cuda_kv_tier_strips_of(ctx, c.body, c.heads, nullptr);
}

static amp_sj_part_args amp_sj_part_make(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_part & c, const int first, const int n) {
    amp_sj_part_args a{};
    GGML_ASSERT(ggml_cuda_kv_tier_strips_of(ctx, c.body, c.heads, &a.tier));
    a.desc  = (const int32_t *) c.desc->data;
    a.first = first;
    a.heads = n;
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJ_GATHER] prompts on an SJ-KVaRN 4/4 cache of which the card holds a part run on the kernels for a cache on the card (%d cells, %d heads of 256 channels); "
                "GGML_CUDA_AMP_SJ_TIER without 4 turns it off\n", c.n_kv, c.heads);
    }
    return a;
}

const int32_t * ggml_cuda_amp_sj_part_gather(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_part & c, const int first, const int n, char * to) {
    amp_sj_part_args a = amp_sj_part_make(ctx, c, first, n);
    a.to      = to;
    a.desc_to = (int32_t *) (to + amp_sj_part_records(c, n));
    ggml_cuda_kernel_launch(amp_sj_part_gather_kernel, ggml_cuda_kernel_launch_params(dim3((uint32_t) amp_sj_part_groups(c), n, 1), dim3(32, AMP_SJ_PART_STRIPS, 1), 0, ctx.stream()), a);
    CUDA_CHECK(cudaGetLastError());
    return a.desc_to;
}

void ggml_cuda_amp_sj_part_expand(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_part & c, const int first, const int n, half2 * k, half2 * v,
        const int from, const int rows, const bool halves) {
    amp_sj_part_args a = amp_sj_part_make(ctx, c, first, n);
    a.k      = k;
    a.v      = v;
    a.from   = from;
    a.rows   = rows;
    a.halves = halves;
    ggml_cuda_kernel_launch(amp_sj_part_expand_kernel, ggml_cuda_kernel_launch_params(dim3(rows/16, n, 1), dim3(32, 8, 1), 2*16*128*sizeof(half2), ctx.stream()), a);
    CUDA_CHECK(cudaGetLastError());
}
