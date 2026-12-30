// See amp-mtn.cuh.
#include "amp-mtn.cuh"
#include "amp-mtn-launch.cuh"
#include "amp-hold.cuh"
#include "g15-q4u-s4.cuh"
#include "ggml-defaults.h"
#include "mmq.cuh"
#include "mmq-act-share.cuh"
#include "prefill-glue.cuh"
#include "quantize.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>

static constexpr int AMP_MTN_MIN  = 9; // fewer rows: amp-mt.cu
static constexpr int AMP_MTN_MAX  = 32;
static constexpr int AMP_MTN_COLS = 64; // of an item, more rows are several items

static int amp_mtn_mode() {
    static const int value = [] {
        const char * e = getenv("GGML_CUDA_AMP_MTN");
        return ggml_defaults_legacy() ? 0 : e && *e ? atoi(e) : 7;
    }();
    return g_cuda_amp_held ? 0 : value;
}

// how n rows are cut into items: how many, columns of each (the last one begins earlier if it would not be full)
static int amp_mtn_parts(const int64_t n, int & cols) {
    const int parts = (int) ((n + AMP_MTN_COLS - 1)/AMP_MTN_COLS);
    cols = (int) ((n + parts - 1)/parts);
    return parts;
}

static bool amp_mtn_type(const int device, const ggml_type type, const int64_t n) {
    const int cc = ggml_cuda_info().devices[device].cc;
    // Q6_K with more than 48 rows needs more shared memory than an SM has, and from 41 on the generic kernels are faster
    const int64_t most = !(amp_mtn_mode() & 4) || type == GGML_TYPE_IQ4_XS ? AMP_MTN_MAX : type == GGML_TYPE_Q6_K ? 40 : amp_mtn::ITEMS*AMP_MTN_COLS;
    return amp_mtn_mode() != 0 && n >= AMP_MTN_MIN && n <= most && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || (type == GGML_TYPE_Q4_0 && (amp_mtn_mode() & 16)) || (type == GGML_TYPE_IQ4_XS && (amp_mtn_mode() & 32))) &&
        GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 890;
}

// Time of a launch in us, size: weights of all its matrices, bytes: of one. Measured on an RTX 3090 Ti (84 SMs, 1.98 GHz) for 1 and 4 matrices of 4 to 68 million weights and 9 to 64
// rows: within 10%. Reading the weights sets the pace up to 32 (Q4_K) to 40 rows (Q5_K), the products from there on
static double amp_mtn_us(const int device, const double bytes, const double size, const int64_t n) {
    int cols;
    const int    parts = amp_mtn_parts(n, cols);
    const double nc    = (cols + 7)/8;
    return 6.0 + 1.3*nc + parts*size/1e6*std::max(1.14*bytes, 0.1375*nc)*84.0/std::max(1, ggml_cuda_info().devices[device].nsm);
}

static double amp_mtn_bytes(const ggml_type type) {
    return (double) ggml_type_size(type)/ggml_blck_size(type);
}

// Packed Q4_K weights (g15-q4u-s4.cuh): the prompt kernels of Q4_K run on a copy that is unpacked for every batch, 59 us per 30 million weights on an RTX 3090.
// GGML_CUDA_AMP_MTN_PACKED = rows from which on they are read as they are here (default 33, the smallest that gains), 0 or LLAMA_DEFAULTS=legacy = the copy
static constexpr double AMP_MTN_PACKED_BYTES = (double) G15_Q4U_BLK_BYTES/G15_Q4U_GROUP_K, AMP_MTN_UNPACK_US = 2.0; // per million weights

int ggml_cuda_amp_mtn_packed_rows() {
    static const int least = [] {
        const char * e = getenv("GGML_CUDA_AMP_MTN_PACKED");
        const int v = e && *e ? atoi(e) : ggml_defaults_legacy() ? 0 : 33;
        return v <= 0 ? INT_MAX : std::max(v, AMP_MTN_MIN);
    }();
    return least;
}

static bool amp_mtn_packed_can(const int device, const ggml_tensor * w, const int64_t n) {
    const int least = ggml_cuda_amp_mtn_packed_rows();
    const int cc = ggml_cuda_info().devices[device].cc;
    return (amp_mtn_mode() & 4) && n >= least && n <= amp_mtn::ITEMS*AMP_MTN_COLS && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 890 &&
        w->type == GGML_TYPE_Q4_K && w->ne[2] == 1 && w->ne[3] == 1 && w->ne[1] >= amp_mtn::ROWS && w->ne[1] <= (1 << 20) && w->ne[1] % G15_Q4U_TILE_ROWS == 0 &&
        w->ne[0] <= (1 << 20) && w->ne[0] % G15_Q4U_GROUP_K == 0 && (uintptr_t) w->data % 16 == 0 && g15_q4u_s4_is_packed(w);
}

static double amp_mtn_packed_other_us(const int device, const ggml_tensor * w, const int64_t n) {
    return ggml_cuda_amp_mm_us(device, w->ne[1], n, w->ne[0]) + 5.0 + AMP_MTN_UNPACK_US*1e-6*(double) ggml_nelements(w);
}

bool ggml_cuda_amp_mtn_packed(const int device, const ggml_tensor * w, const int64_t n) {
    return amp_mtn_packed_can(device, w, n) &&
        (n < AMP_MTN_COLS || amp_mtn_us(device, AMP_MTN_PACKED_BYTES, (double) ggml_nelements(w), n) < amp_mtn_packed_other_us(device, w, n));
}

// whether one matrix alone is faster here than in mmq-few.cu and the generic kernels, or from 64 rows on in amp-mm.cu
bool ggml_cuda_amp_mtn_takes(const int device, const ggml_type type, const int64_t m, const int64_t K, const int64_t n) {
    if (!amp_mtn_type(device, type, n) || m < amp_mtn::ROWS || K % 256 != 0) {
        return false;
    }
    if (amp_mtn_mode() & 8) {
        return true;
    }
    if (type == GGML_TYPE_Q4_0) {
        // against the generic kernel (mmq.cu), six shapes on an RTX 3090: 9 to 63 rows gain 6 to 32%, 64 to 255 rows up to 34% with few weights; with many
        // of them it is as fast from 96 rows on, on 2560 keys faster
        const int64_t size = m*K;
        return n < AMP_MTN_COLS ? size >= 1 << 23 : size >= 1 << 22 && (size <= 1 << 24 || (n <= 128 && K > 2560));
    }
    if (type == GGML_TYPE_IQ4_XS) {
        return m*K >= 1 << 22; // to be measured by shape
    }
    if (n >= AMP_MTN_COLS) {
        return amp_mtn_us(device, amp_mtn_bytes(type), (double) m*K, n) < ggml_cuda_amp_mm_us(device, m, n, K);
    }
    const int64_t size = m*K;
    return size >= (n > 24 ? 1 << 23 : 1 << 25) && (n > 16 || m >= K);
}

static bool amp_mtn_fits(const ggml_type type, const void * x, const size_t nbx, const int64_t m, const int64_t K) {
    return m >= amp_mtn::ROWS && m <= (1 << 20) && K <= (1 << 20) && K % 256 == 0 && ((uintptr_t) x | nbx) % (type == GGML_TYPE_Q6_K ? 2 : type == GGML_TYPE_IQ4_XS ? 8 : 16) == 0;
}

template <int N>
static void amp_mtn_launch_type(ggml_backend_cuda_context & ctx, const ggml_type type, amp_mtn::args & a, cudaStream_t stream) {
    const auto go = [&](auto nc) {
        constexpr int NC = decltype(nc)::value;
        switch (type) {
            case GGML_TYPE_Q4_K: amp_mtn_launch<amp_mtn::q4_k, NC, N>(ctx, a, stream); break;
            case GGML_TYPE_Q5_K: amp_mtn_launch<amp_mtn::q5_k, NC, N>(ctx, a, stream); break;
            case GGML_TYPE_Q4_0: amp_mtn_launch<amp_mtn::q4_0, NC, N>(ctx, a, stream); break;
            default:
                if constexpr (sizeof(amp_mtn::smem<amp_mtn::q6_k, NC, 2>) <= amp_mtn::SMEM_MAX) {
                    amp_mtn_launch<amp_mtn::q6_k, NC, N>(ctx, a, stream);
                    break;
                }
                GGML_ABORT("amp-mtn: %d rows of %s", a.n, ggml_type_name(type));
        }
    };
    amp_mtn_columns(a.n, go);
}

// a: y and K; it: x, nbx, dst, bias, ld and m of n matrices
static void amp_mtn_launch_all(ggml_backend_cuda_context & ctx, const ggml_type type, const bool packed, amp_mtn::args & a, const amp_mtn::item * it, const int n, const int64_t rows, cudaStream_t stream) {
    const int parts = amp_mtn_parts(rows, a.n);
    GGML_ASSERT(n*parts <= amp_mtn::ITEMS);
    a.ny = (int) rows;
    int k = 0;
    for (int i = 0; i < n; ++i) {
        for (int p = 0; p < parts; ++p, ++k) {
            const int col = std::min(p*a.n, (int) rows - a.n);
            a.tiles   += (it[i].m + amp_mtn::ROWS - 1)/amp_mtn::ROWS;
            a.it[k]    = it[i];
            a.it[k].dst += (size_t) col*it[i].ld;
            a.it[k].end  = a.tiles;
            a.it[k].col  = col;
            a.it[k].skip = p*a.n - col;
        }
    }
    const int items = k;
    for (; k < amp_mtn::ITEMS; ++k) {
        a.it[k].end = a.tiles;
    }
    if (packed) {
        ggml_cuda_amp_mtn_packed_launch(ctx, a, items == 1, stream);
    } else if (type == GGML_TYPE_IQ4_XS) {
        ggml_cuda_amp_mtn_iq4_xs_launch(ctx, a, items == 1, stream);
    } else if (items == 1) {
        amp_mtn_launch_type<1>(ctx, type, a, stream);
    } else {
        amp_mtn_launch_type<amp_mtn::ITEMS>(ctx, type, a, stream);
    }

    static std::atomic_flag one = ATOMIC_FLAG_INIT, many = ATOMIC_FLAG_INIT, wide = ATOMIC_FLAG_INIT, pack = ATOMIC_FLAG_INIT, iq4[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (type == GGML_TYPE_IQ4_XS) {
        if (!iq4[n > 1].test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_WARN("[AMP_MTN_IQ4] %d mat-mul%s of 9 to 32 rows on IQ4_XS weights in one launch (first: %d rows, K %d, %d columns); without 32 in GGML_CUDA_AMP_MTN they run as before\n",
                    n, n > 1 ? "s" : "", a.it[0].m, a.K, (int) rows);
        }
        return;
    }
    if (packed) {
        if (!pack.test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_WARN("[AMP_MTN_PACKED] %d mat-mul%s of %d rows on packed Q4_K weights in one launch (first: %d rows, K %d); GGML_CUDA_AMP_MTN_PACKED=0 unpacks them for the prompt kernels\n",
                    n, n > 1 ? "s" : "", (int) rows, a.it[0].m, a.K);
        }
        return;
    }
    if (!(rows > AMP_MTN_MAX ? wide : n > 1 ? many : one).test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MTN] %d mat-mul%s of %s rows in one launch (first: %s, %d rows, K %d, %d columns); GGML_CUDA_AMP_MTN=0 turns it off\n",
                n, n > 1 ? "s" : "", rows > AMP_MTN_MAX ? "33 or more" : "9 to 32", ggml_type_name(type), a.it[0].m, a.K, (int) rows);
    }
}

bool ggml_cuda_amp_mtn_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mm & p, cudaStream_t stream) {
    if (!ggml_cuda_amp_mtn_takes(ctx.device, p.type, p.m, p.K, p.n) || !amp_mtn_fits(p.type, p.x, p.nbx, p.m, p.K) || (uintptr_t) p.y % 16 != 0) {
        return false;
    }
    amp_mtn::args a{};
    a.y = p.y;
    a.K = (int) p.K;
    const amp_mtn::item it = { p.x, p.nbx, p.dst, nullptr, p.ld, (int) p.m, 0, 0, 0 };
    amp_mtn_launch_all(ctx, p.type, false, a, &it, 1, p.n, stream);
    return true;
}

bool ggml_cuda_amp_mtn_groups(const int device, const ggml_tensor * w, const ggml_tensor * x) {
    if (!(amp_mtn_mode() & 2) || x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(x) || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] != x->ne[0]) {
        return false;
    }
    return amp_mtn_packed_can(device, w, x->ne[1]) ||
        (!g15_q4u_s4_is_packed(w) && amp_mtn_type(device, w->type, x->ne[1]) && amp_mtn_fits(w->type, w->data, w->nb[1], w->ne[1], w->ne[0]));
}

int ggml_cuda_amp_mtn_group_fits(const int device, const ggml_cuda_amp_mt_member * it, const int n, const int64_t rows) {
    if (n <= 0) {
        return 0; // it is not filled in
    }
    int cols, k = 0;
    const int most = amp_mtn::ITEMS/amp_mtn_parts(rows, cols);
    const bool packed = g15_q4u_s4_is_packed(it[0].w);
    double size = 0.0, alone = 0.0;
    for (; k < std::min(n, most) && it[k].w->type == it[0].w->type && g15_q4u_s4_is_packed(it[k].w) == packed; ++k) {
        size  += (double) ggml_nelements(it[k].w);
        alone += packed ? amp_mtn_packed_other_us(device, it[k].w, rows) : ggml_cuda_amp_mm_us(device, it[k].w->ne[1], rows, it[k].w->ne[0]);
    }
    return rows < AMP_MTN_COLS || (amp_mtn_mode() & 8) ||
        (k > 1 && amp_mtn_us(device, packed ? AMP_MTN_PACKED_BYTES : amp_mtn_bytes(it[0].w->type), size, rows) < alone) ? k : 0;
}

void ggml_cuda_amp_mtn_group(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mt_member * it, const int n, const ggml_tensor * x) {
    const ggml_type type   = it[0].w->type;
    const int       layout = (int) mmq_get_q8_1_ds_layout(type);
    const int       rows   = (int) x->ne[1];
    const bool      packed = g15_q4u_s4_is_packed(it[0].w);
    amp_mtn::args a{};
    a.K = (int) x->ne[0];
    amp_mtn::item w[amp_mtn::ITEMS];
    for (int k = 0; k < n; ++k) {
        const int m = (int) it[k].w->ne[1];
        w[k] = { (const char *) it[k].w->data, packed ? (size_t) (a.K/G15_Q4U_GROUP_K*G15_Q4U_BLK_BYTES) : it[k].w->nb[1], (float *) it[k].dst->data, it[k].bias ? (const float *) it[k].bias->data : nullptr, m, m, 0, 0, 0 };
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<char> buf(ctx.pool());
    if (!ggml_cuda_prefill_mmq_take(ctx, x, rows, a.K, a.K, layout, false, a.y, n)) {
        ggml_cuda_prefill_assert_not_skipped(ctx, x);
        const size_t bytes = (size_t) (a.K/QK8_1_MMQ)*rows*sizeof(block_q8_1_mmq);
        bool hit = false;
        ggml_cuda_mmq_act_share_allow(x);
        char * own = ggml_cuda_mmq_act_share(ctx, x, layout, a.K, bytes, hit);
        ggml_cuda_mmq_act_share_allow(nullptr);
        if (own == nullptr) {
            own = buf.alloc(bytes);
        }
        if (!hit) {
            quantize_mmq_q8_1_cuda((const float *) x->data, nullptr, own, type, a.K, a.K, 0, 0, a.K, rows, 1, 1, stream, false);
            CUDA_CHECK(cudaGetLastError());
        }
        a.y = own;
    }
    amp_mtn_launch_all(ctx, type, packed, a, w, n, rows, stream);
}

bool ggml_cuda_amp_mtn_packed_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, ggml_tensor * dst) {
    if (w->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 || w->ne[0] != x->ne[0] ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) || !ggml_cuda_amp_mtn_packed(ctx.device, w, x->ne[1])) {
        return false;
    }
    const ggml_cuda_amp_mt_member it = { w, nullptr, dst };
    ggml_cuda_amp_mtn_group(ctx, &it, 1, x);
    return true;
}
