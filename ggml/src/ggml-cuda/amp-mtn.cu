// See amp-mtn.cuh.
#include "amp-mtn.cuh"
#include "amp-mtn-kernel.cuh"
#include "amp-attn.cuh"
#include "ggml-defaults.h"
#include "mmq.cuh"
#include "mmq-act-share.cuh"
#include "prefill-glue.cuh"
#include "quantize.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>
#include <type_traits>

static constexpr int AMP_MTN_MIN = 9; // fewer rows: amp-mt.cu
static constexpr int AMP_MTN_MAX = 32;
static constexpr int AMP_MTN_MAX_WIDE = 63; // from 64 on: amp-mm.cu

static int amp_mtn_mode() {
    static const int value = [] {
        const char * e = getenv("GGML_CUDA_AMP_MTN"); // off until measured
        return e && !ggml_defaults_legacy() ? atoi(e) : 0;
    }();
    return value;
}

bool ggml_cuda_amp_mtn_takes(const int device, const ggml_type type, const int64_t n) {
    const int cc = ggml_cuda_info().devices[device].cc;
    // two steps of Q6_K with more than 48 rows are more than the shared memory of an SM
    const int64_t most = !(amp_mtn_mode() & 4) ? AMP_MTN_MAX : type == GGML_TYPE_Q6_K ? 48 : AMP_MTN_MAX_WIDE;
    return amp_mtn_mode() != 0 && n >= AMP_MTN_MIN && n <= most && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) &&
        GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 890;
}

static bool amp_mtn_fits(const ggml_type type, const void * x, const size_t nbx, const int64_t m, const int64_t K) {
    return m >= amp_mtn::ROWS && m <= (1 << 20) && K <= (1 << 20) && K % 256 == 0 && ((uintptr_t) x | nbx) % (type == GGML_TYPE_Q6_K ? 2 : 16) == 0;
}

// a: everything but blocks, part and count
template <typename T, int NC, int N>
static void amp_mtn_launch(ggml_backend_cuda_context & ctx, amp_mtn::args & a, cudaStream_t stream) {
    constexpr int ST = amp_mtn::STEPS<T, NC>;
    constexpr int smem = (int) sizeof(amp_mtn::smem<T, NC, ST>);
    static constexpr auto kernel = amp_mtn::kernel<T, NC, ST, N>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, smem); // per device
    a.blocks = std::min({ ggml_cuda_info().devices[ctx.device].nsm, a.tiles*(a.K/256), AMP_ATTN_COUNTERS/amp_mtn::NW });
    ggml_cuda_pool_alloc<char> part(ctx.pool(), a.blocks*amp_mtn::part_bytes<NC>);
    a.part  = (float *) part.get();
    a.count = ggml_cuda_amp_attn_counters(ctx);
    amp_mtn::kernel<T, NC, ST, N><<<dim3(a.blocks, 1, 1), dim3(amp_mtn::NT, 1, 1), smem, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int N>
static void amp_mtn_launch(ggml_backend_cuda_context & ctx, const ggml_type type, amp_mtn::args & a, cudaStream_t stream) {
    const auto go = [&](auto nc) {
        constexpr int NC = decltype(nc)::value;
        switch (type) {
            case GGML_TYPE_Q4_K: amp_mtn_launch<amp_mtn::q4_k, NC, N>(ctx, a, stream); break;
            case GGML_TYPE_Q5_K: amp_mtn_launch<amp_mtn::q5_k, NC, N>(ctx, a, stream); break;
            default:
                if constexpr (sizeof(amp_mtn::smem<amp_mtn::q6_k, NC, 2>) <= 102400) {
                    amp_mtn_launch<amp_mtn::q6_k, NC, N>(ctx, a, stream);
                    break;
                }
                GGML_ABORT("amp-mtn: %d rows of %s", a.n, ggml_type_name(type));
        }
    };
    switch ((a.n + 7)/8) { // groups of 8 columns
        case 2:  go(std::integral_constant<int, 2>{}); break;
        case 3:  go(std::integral_constant<int, 3>{}); break;
        case 4:  go(std::integral_constant<int, 4>{}); break;
        case 5:  go(std::integral_constant<int, 5>{}); break;
        case 6:  go(std::integral_constant<int, 6>{}); break;
        case 7:  go(std::integral_constant<int, 7>{}); break;
        case 8:  go(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("amp-mtn: %d rows", a.n);
    }
}

static void amp_mtn_log(const ggml_type type, const amp_mtn::args & a, const int n) {
    static std::atomic_flag one = ATOMIC_FLAG_INIT, many = ATOMIC_FLAG_INIT, wide = ATOMIC_FLAG_INIT;
    if (!(a.n > AMP_MTN_MAX ? wide : n > 1 ? many : one).test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MTN] %d mat-mul%s of %s rows in one launch (first: %s, %d rows, K %d, %d columns); GGML_CUDA_AMP_MTN=0 turns it off\n",
                n, n > 1 ? "s" : "", a.n > AMP_MTN_MAX ? "33 to 63" : "9 to 32", ggml_type_name(type), a.it[0].m, a.K, a.n);
    }
}

bool ggml_cuda_amp_mtn_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mm & p, cudaStream_t stream) {
    if (!ggml_cuda_amp_mtn_takes(ctx.device, p.type, p.n) || !amp_mtn_fits(p.type, p.x, p.nbx, p.m, p.K) || (uintptr_t) p.y % 16 != 0) {
        return false;
    }
    amp_mtn::args a{};
    a.y     = p.y;
    a.n     = (int) p.n;
    a.K     = (int) p.K;
    a.tiles = (int) ((p.m + amp_mtn::ROWS - 1)/amp_mtn::ROWS);
    a.it[0] = { p.x, p.nbx, p.dst, nullptr, p.ld, (int) p.m, a.tiles };
    amp_mtn_launch<1>(ctx, p.type, a, stream);
    amp_mtn_log(p.type, a, 1);
    return true;
}

bool ggml_cuda_amp_mtn_groups(const int device, const ggml_tensor * w, const ggml_tensor * x) {
    return (amp_mtn_mode() & 2) && ggml_cuda_amp_mtn_takes(device, w->type, x->ne[1]) && amp_mtn_fits(w->type, w->data, w->nb[1], w->ne[1], w->ne[0]) &&
        x->type == GGML_TYPE_F32 && x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x) && w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] == x->ne[0];
}

int ggml_cuda_amp_mtn_group_fits(const ggml_cuda_amp_mt_member * it, const int n) {
    int k = 0;
    while (k < std::min(n, amp_mtn::ITEMS) && it[k].w->type == it[0].w->type) {
        ++k;
    }
    return k;
}

void ggml_cuda_amp_mtn_group(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mt_member * it, const int n, const ggml_tensor * x) {
    const ggml_type type   = it[0].w->type;
    const int       layout = (int) mmq_get_q8_1_ds_layout(type);
    amp_mtn::args a{};
    a.n = (int) x->ne[1];
    a.K = (int) x->ne[0];
    for (int k = 0; k < amp_mtn::ITEMS; ++k) {
        if (k < n) {
            const ggml_tensor * w = it[k].w;
            const int m = (int) w->ne[1];
            a.tiles += (m + amp_mtn::ROWS - 1)/amp_mtn::ROWS;
            a.it[k]  = { (const char *) w->data, w->nb[1], (float *) it[k].dst->data, it[k].bias ? (const float *) it[k].bias->data : nullptr, m, m, 0 };
        }
        a.it[k].end = a.tiles;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<char> buf(ctx.pool());
    if (!ggml_cuda_prefill_mmq_take(ctx, x, a.n, a.K, a.K, layout, false, a.y, n)) {
        ggml_cuda_prefill_assert_not_skipped(ctx, x);
        const size_t bytes = (size_t) (a.K/QK8_1_MMQ)*a.n*sizeof(block_q8_1_mmq);
        bool hit = false;
        ggml_cuda_mmq_act_share_allow(x);
        char * own = ggml_cuda_mmq_act_share(ctx, x, layout, a.K, bytes, hit);
        ggml_cuda_mmq_act_share_allow(nullptr);
        if (own == nullptr) {
            own = buf.alloc(bytes);
        }
        if (!hit) {
            quantize_mmq_q8_1_cuda((const float *) x->data, nullptr, own, type, a.K, a.K, 0, 0, a.K, a.n, 1, 1, stream, false);
            CUDA_CHECK(cudaGetLastError());
        }
        a.y = own;
    }
    amp_mtn_launch<amp_mtn::ITEMS>(ctx, type, a, stream);
    amp_mtn_log(type, a, n);
}
