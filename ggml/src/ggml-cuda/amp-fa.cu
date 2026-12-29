// See amp-fa.cuh and amp-fa-kernel.cuh.
#include "amp-fa.cuh"
#include "amp-fa-kernel.cuh"
#include "amp-fa8.cuh"
#include "amp-fa-act.cuh"
#include "amp-hold.cuh"
#include "mmvq.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"
#include "ggml-inksjd128.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

static constexpr int AMP_FA_SUMS_HALF_RATE = 1; // the sums on cards that add in F32 at half rate

static bool amp_fa_on(const int cc) {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA");
        return e && e[0] ? (atoi(e) != 0 ? 1 : 0) : (ggml_defaults_legacy() ? 0 : -1);
    }();
    return mode != 0 && ampere_mma_available(cc) && cc >= 800 && cc < 890;
}

// Rate of the tensor cores with F32 sums over the rate with F16 sums: 0.5 on GA10x as sold, 1 on GA100 and on cards with the full rate. Measured
// on a stream of its own, 24 launches of about 20 us. A failed measurement counts as the full rate.
static float amp_fa_measure_f32_rate(const int device) {
    float rate = 1.0f;
    const int nsm = std::max(1, ggml_cuda_info().devices[device].nsm);
    cudaStream_t stream = nullptr;
    cudaEvent_t ev[25] = {};
    void * out = nullptr;
    bool ok = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess && cudaMalloc(&out, sizeof(uint32_t)) == cudaSuccess;
    for (cudaEvent_t & e : ev) {
        ok = ok && cudaEventCreateWithFlags(&e, cudaEventBlockingSync) == cudaSuccess;
    }
    for (int i = 0; ok && i < 25; ++i) {
        ok = cudaEventRecord(ev[i], stream) == cudaSuccess;
        if (i < 24 && (i + 1)/2 % 2 == 0) {
            amp_fa::amp_fa_rate<true><<<nsm, amp_fa::NT, 0, stream>>>((uint32_t *) out, 128);
        } else if (i < 24) {
            amp_fa::amp_fa_rate<false><<<nsm, amp_fa::NT, 0, stream>>>((uint32_t *) out, 128);
        }
    }
    ok = ok && cudaEventSynchronize(ev[24]) == cudaSuccess;
    float best[2] = { 1e9f, 1e9f }; // ms with F32, F16 sums
    for (int i = 0; ok && i < 24; ++i) {
        float ms = 0.0f;
        ok = cudaEventElapsedTime(&ms, ev[i], ev[i + 1]) == cudaSuccess;
        float & b = best[(i + 1)/2 % 2 == 0];
        b = std::min(b, ms);
    }
    for (cudaEvent_t e : ev) {
        if (e) {
            cudaEventDestroy(e);
        }
    }
    if (out) {
        cudaFree(out);
    }
    if (stream) {
        cudaStreamDestroy(stream);
    }
    cudaGetLastError();
    if (ok && best[0] > 0.0f) {
        rate = best[1]/best[0];
    }
    return rate;
}

// True where F32 sums run at half the rate. Once per device; one disturbed measurement cannot say so, three of three must
static bool amp_fa_half_rate(const int device) {
    static std::mutex mutex;
    static int8_t half[GGML_CUDA_MAX_DEVICES] = {}; // 0: not measured, 1: full rate, 2: half rate
    std::lock_guard<std::mutex> lock(mutex);
    if (half[device] == 0) {
        float hi = 0.0f;
        for (int i = 0; i < 3 && hi < 0.75f; ++i) {
            hi = std::max(hi, amp_fa_measure_f32_rate(device));
        }
        half[device] = hi < 0.75f ? 2 : 1;
        GGML_LOG_INFO("[AMP_FA] device %d: mat-mul rate with F32 sums over F16 sums %.2f, %s\n", device, hi, hi < 0.75f ? "half rate" : "full rate");
    }
    return half[device] == 2;
}

// Which sums the kernel uses, see amp-fa-kernel.cuh: F32 where they cost nothing. GGML_CUDA_AMP_FA_SUMS=0..4 picks one.
static int amp_fa_sums(const int device) {
    static const int pick = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA_SUMS");
        return e && e[0] ? std::min(4, std::max(0, atoi(e))) : -1;
    }();
    return pick >= 0 ? pick : amp_fa_half_rate(device) ? AMP_FA_SUMS_HALF_RATE : 0;
}

// Q K^T in int8 (amp-fa8-kernel.cuh). GGML_CUDA_AMP_FA_I8=1 on, not set or 0: F16 products
static bool amp_fa_i8() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA_I8");
        return e && atoi(e) != 0;
    }();
    return on;
}

static thread_local ggml_cuda_fa_act_want * amp_fa_wanted = nullptr;

bool ggml_cuda_fa_act_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA_ACT"); // off until measured
        return e && atoi(e) != 0;
    }();
    return on;
}

void ggml_cuda_fa_act_ask(ggml_cuda_fa_act_want * want) {
    amp_fa_wanted = want;
}

amp_fa_act ggml_cuda_fa_act_part(const void * dst, const int64_t D, const int64_t heads, const int64_t rows, const size_t nb_head, const size_t nb_row) {
    ggml_cuda_fa_act_want * w = amp_fa_wanted;
    const ptrdiff_t off = w ? (const char *) dst - w->dst : -1;
    const ptrdiff_t nb  = w ? w->K*(ptrdiff_t) sizeof(float) : 0;
    if (off < 0 || off >= nb*w->rows || D % 128 != 0 || nb_head != D*sizeof(float) || nb_row != (size_t) nb) {
        return {};
    }
    const int64_t row = off/nb, at = off%nb/(ptrdiff_t) sizeof(float); // first row, first value of the row
    if (at % 128 != 0 || off % (128*(ptrdiff_t) sizeof(float)) != 0 || at + heads*D > w->K || row + rows > w->rows) {
        return {};
    }
    amp_fa_act a = w->act;
    a.row0   = row;
    a.chunk0 = (int) (at/128);
    w->done += heads*D*rows;
    return a;
}

void ggml_cuda_amp_fa_few_launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, int D, int sums, dim3 grid); // amp-fa-few.cu
void ggml_cuda_amp_fa_rec_launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, int sums, dim3 grid);        // amp-fa-rec.cu
void ggml_cuda_amp_fa_wide_launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, int64_t DK, int sums, dim3 grid); // amp-fa-wide.cu

struct amp_fa_mask {
    const ggml_tensor * t;
    int64_t             stream;
};

template <int D, int SUMS, bool SJ = false>
static void amp_fa_launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const dim3 grid) {
    using namespace amp_fa;
    if constexpr (D == 128 && !SJ) {
        if (a.sj) {
            amp_fa_launch<D, SUMS, true>(ctx, a, grid);
            return;
        }
    }
    static bool raised[GGML_CUDA_MAX_DEVICES] = {};
    if (!raised[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(amp_fa_prompt<D, SUMS, SJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem<D>::bytes));
        raised[ctx.device] = true;
    }
    amp_fa_prompt<D, SUMS, SJ><<<grid, NT, smem<D>::bytes, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

// The flags of a mask are the same for every layer that reads it: built once per graph, while the mask is a tensor of the graph and not a copy in the
// pool. nullptr: no room for them (have = false: to be built)
static uint8_t * amp_fa_shared_flags(ggml_backend_cuda_context & ctx, const amp_fa_mask & m, const int D /* of the head size with these key tiles */, const int n_q, const int n_kv, const size_t bytes, bool & have) {
    have = false;
    const ggml_backend_buffer_t buf = m.t->view_src ? m.t->view_src->buffer : m.t->buffer;
    if (buf == nullptr || !ggml_cuda_q8_cacheable(ctx, bytes)) {
        return nullptr;
    }
    const char * base = (const char *) ggml_backend_buffer_get_base(buf);
    if ((const char *) m.t->data < base || (const char *) m.t->data >= base + ggml_backend_buffer_get_size(buf)) {
        return nullptr;
    }
    const int64_t tag = ((((m.stream*8 + D/64) << 23) | n_q) << 25) | n_kv;
    uint8_t * f = (uint8_t *) ggml_cuda_q8_cache_lookup(ctx, m.t, GGML_TYPE_Q4_K, bytes, tag);
    have = f != nullptr;
    return have ? f : (uint8_t *) ggml_cuda_q8_cache_claim(ctx, m.t, GGML_TYPE_Q4_K, bytes, tag);
}

template <int D>
static void amp_fa_run(ggml_backend_cuda_context & ctx, amp_fa_args a, const int heads, const int sums, const amp_fa_mask & m, const ggml_cuda_amp_fa_part * part = nullptr, const int64_t DK = D) { // DK: values of a row of K
    using namespace amp_fa;
    constexpr bool WIDE = D == 512;
    constexpr int  BN   = WIDE ? GGML_CUDA_AMP_FA_WIDE_KEYS : KEYS<D>;
    const int nsm = std::max(1, ggml_cuda_info().devices[ctx.device].nsm);
    const int n_qt = (a.n_q + ROWS - 1)/ROWS; // rows of the flags
    const int n_bt = WIDE ? (a.n_q + GGML_CUDA_AMP_FA_WIDE_ROWS - 1)/GGML_CUDA_AMP_FA_WIDE_ROWS : n_qt; // blocks for the queries of a head
    a.n_ktiles = a.n_kv/BN;
    a.p_exp    = p_exp(sums);

    // One block runs per SM, so the blocks finish in waves: split the rows by keys where that fills the last wave better
    const int64_t row_bytes = (int64_t) a.n_q*heads*(D*sizeof(float) + sizeof(float2));
    static const int64_t part_limit = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA_PART_MIB"); // pool memory for the partial sums of rows that are split by keys
        return (int64_t) (e && atoi(e) > 0 ? atoi(e) : 32) << 20;
    }();
    const int few = !WIDE && part == nullptr && a.q_scale == nullptr && ggml_cuda_amp_fa_few(a.n_kv) > 0 && (a.n_q < 96 || sums <= 1) ? ggml_cuda_amp_fa_few_rows(a.n_q, a.gqa) : 0;
    int tiles = heads;
    if (few > 0) {
        a.few_rows  = few;
        a.few_tiles = (a.gqa*few + ROWS - 1)/ROWS;
        a.few_heads = heads;
        tiles       = heads/a.gqa*a.few_tiles;
    }
    a.segs = part ? part->segs : ggml_cuda_amp_fa_segs((int64_t) (few > 0 ? 1 : n_bt)*tiles, nsm, a.n_ktiles, row_bytes, part_limit, few > 0);
    const dim3 grid(few > 0 ? 1 : n_bt, tiles, a.segs);
    if (part) {
        // the kernel divides where a row is not split. Twice the pieces over twice the tiles, of which only the first half is launched: the same ranges, never divided
        a.segs     *= 2;
        a.n_ktiles *= 2;
    }
    const size_t n_flags = GGML_PAD((size_t) n_qt*a.n_ktiles, 128);
    bool have = false;
    uint8_t * flags = part ? nullptr : amp_fa_shared_flags(ctx, m, 8192/BN, a.n_q, a.n_kv, n_flags, have);
    const size_t own = flags ? 0 : n_flags;
    ggml_cuda_pool_alloc<char> pool(ctx.pool());
    if (own > 0 || a.segs > 1) {
        pool.alloc(own + (a.segs > 1 && !part ? a.segs*row_bytes : 0));
    }
    flags     = flags ? flags : (uint8_t *) pool.get();
    a.flags   = flags;
    a.part    = (float *) (pool.get() + own);
    a.part_ml = (float2 *) (a.part + (size_t) a.segs*a.n_q*heads*D);
    if (part) {
        a.part    = part->sums;
        a.part_ml = part->ml;
    }

    cudaStream_t stream = ctx.stream();
    if (!have) {
        if (a.bits) {
            amp_fa_flags_bits<BN><<<dim3(n_qt, (a.n_kv + 1023)/1024, 1), dim3(32, 8, 1), 1024/BN*sizeof(uint32_t), stream>>>((const uint32_t *) a.mask, a.mask_stride, flags, a.n_q, a.n_kv, a.n_ktiles);
        } else {
            amp_fa_flags<BN><<<dim3(n_qt, (a.n_kv + 255)/256, 1), dim3(32, 8, 1), 256/BN*sizeof(uint32_t), stream>>>(a.mask, a.mask_stride, flags, a.n_q, a.n_kv, a.n_ktiles);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if constexpr (WIDE) {
        ggml_cuda_amp_fa_wide_launch(ctx, a, DK, sums, grid);
    } else if (a.body != nullptr) {
        ggml_cuda_amp_fa_rec_launch(ctx, a, sums, grid);
    } else if (few > 0) {
        ggml_cuda_amp_fa_few_launch(ctx, a, D, sums, grid);
    } else if (a.q_scale != nullptr) {
        ggml_cuda_amp_fa8_launch(ctx, a, D, sums, grid);
    } else {
        switch (sums) {
            case 0:  amp_fa_launch<D, 0>(ctx, a, grid); break;
            case 1:  amp_fa_launch<D, 1>(ctx, a, grid); break;
            case 2:  amp_fa_launch<D, 2>(ctx, a, grid); break;
            case 3:  amp_fa_launch<D, 3>(ctx, a, grid); break;
            default: amp_fa_launch<D, 4>(ctx, a, grid); break;
        }
    }
    if (a.segs > 1 && !part) {
        amp_fa_merge<D><<<(unsigned) (((int64_t) a.n_q*heads + 7)/8), dim3(32, 8, 1), 0, stream>>>(a, heads);
        CUDA_CHECK(cudaGetLastError());
    }
}

// 8-bit rows of Q and K, then the attention, for as many heads of K at a time as fit into the pool memory it may take
template <int D>
static void amp_fa8_run(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const int heads, const int sums, const amp_fa_mask & mask) {
    static const size_t limit = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA_I8_MIB"); // pool memory for the 8-bit rows
        return (size_t) (e && atoi(e) > 0 ? atoi(e) : 64) << 20;
    }();
    const int hkv = heads/a.gqa;
    int nh = hkv, runs = 1; // even runs
    while (nh > 1 && ggml_cuda_amp_fa8_rows::bytes(D, a.n_kv, a.n_q, nh, a.gqa) > limit) {
        ++runs;
        nh = (hkv + runs - 1)/runs;
    }
    ggml_cuda_pool_alloc<char> pool(ctx.pool(), ggml_cuda_amp_fa8_rows::bytes(D, a.n_kv, a.n_q, nh, a.gqa));
    const ggml_cuda_amp_fa8_rows rows(pool.get(), D, a.n_kv, a.n_q, nh, a.gqa);
    for (int h = 0; h < hkv; h += nh) {
        const int m = std::min(nh, hkv - h);
        amp_fa_args b = a;
        b.K   = a.K + h*a.k_nb2;
        b.Q   = a.Q + (int64_t) h*a.gqa*a.q_nb2;
        b.V   = a.V + h*a.v_nb2;
        b.dst = a.dst + (int64_t) h*a.gqa*a.dst_h;
        b.sinks = a.sinks ? a.sinks + h*a.gqa : nullptr;
        amp_fa_run<D>(ctx, ggml_cuda_amp_fa8_prep(ctx, b, rows, D, m), m*a.gqa, sums, mask);
    }
}

bool ggml_cuda_amp_fa_mask_bits(const int device) {
    return amp_fa_on(ggml_cuda_info().devices[device].cc);
}

static int amp_fa_rec_which() {
    static const int which = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA_REC");
        return ggml_defaults_legacy() ? 0 : e && *e ? atoi(e) : 11;
    }();
    return which;
}

bool ggml_cuda_amp_fa_long(const int device, const ggml_tensor * dst) {
    return (amp_fa_rec_which() & 8) != 0 && amp_fa_on(ggml_cuda_info().devices[device].cc) && dst->src[6] != nullptr && dst->src[1]->ne[2] == 1 &&
        dst->src[3] != nullptr && ggml_flash_attn_ext_mask_packed(dst->src[3]) && ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst);
}

bool ggml_cuda_amp_fa_rec_on(const int device, const int64_t T, const bool no_room) {
    const int which = amp_fa_rec_which();
    const int asked = (T < 128 ? 1 : T < 384 ? 2 : 4) | (no_room ? 8 : 0);
    return !g_cuda_amp_held && (which & asked) != 0 && amp_fa_on(ggml_cuda_info().devices[device].cc) && !amp_fa_i8() && amp_fa_sums(device) <= 1;
}

bool ggml_cuda_amp_fa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const amp_sjp_row * sj, const ggml_cuda_amp_fa_records * rec, const ggml_cuda_amp_fa_part * part) {
    if (!amp_fa_on(ggml_cuda_info().devices[ctx.device].cc) || (sj != nullptr && (dst->src[0]->ne[0] != 128 || amp_fa_i8())) ||
            (part != nullptr && (sj != nullptr || rec != nullptr || dst->src[4] != nullptr || dst->src[0]->ne[3] != 1))) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    if (dst->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || M == nullptr || (M->type != GGML_TYPE_F16 && M->type != GGML_TYPE_I32)) {
        return false;
    }
    const bool bits = M->type == GGML_TYPE_I32; // one bit per cell
    const ggml_tensor * sinks = dst->src[4];
    if (sinks != nullptr && (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != Q->ne[2] || !ggml_is_vector(sinks))) {
        return false;
    }
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false; // the fork's extra inputs
        }
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) { // 3: precision, see the sums in amp-fa-kernel.cuh
        const int32_t p = ggml_get_op_params_i32(dst, i);
        if (p != 0 && !(i == GGML_FA_MASK_ARBITRARY_PARAM && p == GGML_FA_MASK_ARBITRARY_BIT)) {
            return false;
        }
    }
    const int64_t D = Q->ne[0], T = Q->ne[1], H = Q->ne[2], ns = Q->ne[3], Hkv = K->ne[2], n_kv = rec ? rec->n_kv : K->ne[1];
    const int64_t DV = V->ne[0];
    const bool wide = (D == 512 || D == 576) && ggml_cuda_amp_fa_wide_takes(D, DV);
    if (wide && (sj != nullptr || part != nullptr || T < 96)) {
        return false;
    }
    if ((D != 64 && D != 128 && D != 256 && !wide) || K->ne[0] != D || (V->ne[0] != D && !wide) || Hkv < 1 || H % Hkv != 0 || (T < 96 && !part && !ggml_cuda_amp_fa_few_takes(T, H/Hkv, n_kv)) || T > (1 << 22) || K->ne[3] != ns || V->ne[3] != ns || V->ne[2] != Hkv ||
            V->ne[1] != K->ne[1] || (rec && (sj == nullptr || ns != 1 || Hkv % 2 != 0)) || H > 65535 || n_kv % 256 != 0 || n_kv > (1 << 24) || K->nb[1] > UINT32_MAX || V->nb[1] > UINT32_MAX || M->ne[0]*(bits ? 32 : 1) < n_kv || M->ne[1] < T || M->ne[2] != 1 ||
            M->ne[3] != ns || M->nb[0] != (bits ? sizeof(uint32_t) : sizeof(half)) || Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) ||
            dst->nb[0] != sizeof(float) || dst->ne[0] != DV || dst->ne[1] != H || dst->ne[2] != T) {
        return false;
    }
    uintptr_t al = (uintptr_t) dst->data;
    for (const ggml_tensor * t : { Q, K, V, M, (const ggml_tensor *) dst }) {
        al |= (uintptr_t) t->data | t->nb[1] | t->nb[2] | t->nb[3];
    }
    if (al % 16 != 0) {
        return false;
    }
    const int  sums = amp_fa_sums(ctx.device);
    const bool i8   = !wide && amp_fa_i8() && T*n_kv >= (1 << 20) && !part; // small launches do not pay for the rotation
    for (int64_t s = 0; s < ns; ++s) {
        amp_fa_args a{};
        a.Q     = (const char *) Q->data + s*Q->nb[3];
        a.K     = (const char *) K->data + s*K->nb[3];
        a.V     = (const char *) V->data + s*V->nb[3];
        a.mask  = (const uint16_t *) ((const char *) M->data + s*M->nb[3]);
        a.dst   = (float *) ((char *) dst->data + s*dst->nb[3]);
        a.q_nb1 = Q->nb[1];
        a.q_nb2 = Q->nb[2];
        a.k_nb1 = K->nb[1];
        a.k_nb2 = K->nb[2];
        a.v_nb1 = V->nb[1];
        a.v_nb2 = V->nb[2];
        a.bits  = bits;
        a.mask_stride = M->nb[1]/M->nb[0];
        a.dst_h = dst->nb[1]/sizeof(float);
        a.dst_q = dst->nb[2]/sizeof(float);
        a.n_q   = (int) T;
        a.n_kv  = (int) n_kv;
        a.gqa   = (int) (H/Hkv);
        a.scale = scale;
        a.sinks = sinks ? (const float *) sinks->data : nullptr;
        a.act   = i8 || part || wide ? amp_fa_act{} : ggml_cuda_fa_act_part(a.dst, D, H, T, dst->nb[1], dst->nb[2]);
        a.sj    = sj != nullptr;
        a.in    = sj ? *sj : amp_sjp_row{};
        a.body  = rec ? rec->body : nullptr;
        a.desc  = rec ? rec->desc : nullptr;
        const amp_fa_mask m = { M, s };
        if (wide) {
            amp_fa_run<512>(ctx, a, (int) H, sums, m, nullptr, D);
        } else if (i8) {
            D == 64 ? amp_fa8_run<64>(ctx, a, (int) H, sums, m) : D == 128 ? amp_fa8_run<128>(ctx, a, (int) H, sums, m) : amp_fa8_run<256>(ctx, a, (int) H, sums, m);
        } else {
            D == 64 ? amp_fa_run<64>(ctx, a, (int) H, sums, m, part) : D == 128 ? amp_fa_run<128>(ctx, a, (int) H, sums, m, part) : amp_fa_run<256>(ctx, a, (int) H, sums, m, part);
        }
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT, logged_few[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (T < 96 && !logged_few[sj != nullptr].test_and_set(std::memory_order_relaxed)) {
        const int per = ggml_cuda_amp_fa_few_rows(T, H/Hkv);
        GGML_LOG_WARN("[AMP_FA_FEW] prompt attention of a few tokens%s (head size %d, %d x %d query heads, %d tokens, %d cells, %d rows per head in tiles of 128); GGML_CUDA_AMP_FA_FEW=0 turns it off\n",
                sj ? " on an SJ-KVaRN cache" : "", (int) D, (int) Hkv, (int) (H/Hkv), (int) T, (int) n_kv, per > 0 ? per : 128);
    }
    if (T >= 96 && !logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_FA] tensor-core prompt attention (head size %d, %d x %d query heads, %d queries, %d cells, sums %d%s%s); GGML_CUDA_AMP_FA=0 turns it off\n",
                (int) D, (int) Hkv, (int) (H/Hkv), (int) T, (int) n_kv, sums, i8 ? ", Q K^T in int8" : "", bits ? ", one-bit mask" : "");
    }
    return true;
}
