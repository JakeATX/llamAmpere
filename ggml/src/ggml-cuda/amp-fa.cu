// See amp-fa.cuh and amp-fa-kernel.cuh.
#include "amp-fa.cuh"
#include "amp-fa-kernel.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

static bool amp_fa_on(const int cc) {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA");
        return e && e[0] ? (atoi(e) != 0 ? 1 : 0) : (ggml_defaults_legacy() ? 0 : -1);
    }();
    return mode != 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 890;
}

template <int D>
static void amp_fa_run(ggml_backend_cuda_context & ctx, amp_fa_args a, const int heads) {
    using namespace amp_fa;
    constexpr int BN = KEYS<D>;
    const int nsm = std::max(1, ggml_cuda_info().devices[ctx.device].nsm);
    const int n_qt = (a.n_q + ROWS - 1)/ROWS;
    a.n_ktiles = a.n_kv/BN;

    // One block runs per SM, so the blocks finish in waves: split the rows by keys where that fills the last wave better
    const int64_t row_bytes = (int64_t) a.n_q*heads*(D*sizeof(float) + sizeof(float2));
    static const int64_t part_limit = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA_PART_MIB"); // pool memory for the partial sums of rows that are split by keys
        return (int64_t) (e && atoi(e) > 0 ? atoi(e) : 32) << 20;
    }();
    a.segs = ggml_cuda_amp_fa_segs((int64_t) n_qt*heads, nsm, a.n_ktiles, row_bytes, part_limit);
    const size_t n_flags = GGML_PAD((size_t) n_qt*a.n_ktiles, 128);
    ggml_cuda_pool_alloc<char> pool(ctx.pool(), n_flags + (a.segs > 1 ? a.segs*row_bytes : 0));
    uint8_t * flags = (uint8_t *) pool.get();
    a.flags   = flags;
    a.part    = (float *) (pool.get() + n_flags);
    a.part_ml = (float2 *) (a.part + (size_t) a.segs*a.n_q*heads*D);

    cudaStream_t stream = ctx.stream();
    amp_fa_flags<BN><<<dim3(n_qt, (a.n_kv + 255)/256, 1), dim3(32, 8, 1), 256/BN*sizeof(uint32_t), stream>>>(a.mask, a.mask_stride, flags, a.n_q, a.n_kv, a.n_ktiles);
    CUDA_CHECK(cudaGetLastError());
    static bool raised[GGML_CUDA_MAX_DEVICES] = {};
    if (!raised[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(amp_fa_prompt<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem<D>::bytes));
        raised[ctx.device] = true;
    }
    amp_fa_prompt<D><<<dim3(n_qt, heads, a.segs), NT, smem<D>::bytes, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    if (a.segs > 1) {
        amp_fa_merge<D><<<(unsigned) (((int64_t) a.n_q*heads + 7)/8), dim3(32, 8, 1), 0, stream>>>(a, heads);
        CUDA_CHECK(cudaGetLastError());
    }
}

bool ggml_cuda_amp_fa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!amp_fa_on(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    if (dst->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || M == nullptr || M->type != GGML_TYPE_F16) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false; // sinks and the fork's extra inputs
        }
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) { // 3: precision, the sums here are F32
        const int32_t p = ggml_get_op_params_i32(dst, i);
        if (p != 0 && !(i == GGML_FA_MASK_ARBITRARY_PARAM && p == GGML_FA_MASK_ARBITRARY_BIT)) {
            return false;
        }
    }
    const int64_t D = Q->ne[0], T = Q->ne[1], H = Q->ne[2], ns = Q->ne[3], Hkv = K->ne[2], n_kv = K->ne[1];
    if ((D != 64 && D != 128 && D != 256) || K->ne[0] != D || V->ne[0] != D || T < 96 || T > (1 << 22) || K->ne[3] != ns || V->ne[3] != ns || V->ne[2] != Hkv ||
            V->ne[1] != n_kv || H % Hkv != 0 || H > 65535 || n_kv % 256 != 0 || n_kv > (1 << 24) || K->nb[1] > UINT32_MAX || V->nb[1] > UINT32_MAX || M->ne[0] < n_kv || M->ne[1] < T || M->ne[2] != 1 ||
            M->ne[3] != ns || M->nb[0] != sizeof(half) || Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) ||
            dst->nb[0] != sizeof(float) || dst->ne[0] != D || dst->ne[1] != H || dst->ne[2] != T) {
        return false;
    }
    uintptr_t al = (uintptr_t) dst->data;
    for (const ggml_tensor * t : { Q, K, V, M, (const ggml_tensor *) dst }) {
        al |= (uintptr_t) t->data | t->nb[1] | t->nb[2] | t->nb[3];
    }
    if (al % 16 != 0) {
        return false;
    }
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
        a.mask_stride = M->nb[1]/sizeof(half);
        a.dst_h = dst->nb[1]/sizeof(float);
        a.dst_q = dst->nb[2]/sizeof(float);
        a.n_q   = (int) T;
        a.n_kv  = (int) n_kv;
        a.gqa   = (int) (H/Hkv);
        a.scale = scale;
        D == 64 ? amp_fa_run<64>(ctx, a, (int) H) : D == 128 ? amp_fa_run<128>(ctx, a, (int) H) : amp_fa_run<256>(ctx, a, (int) H);
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_FA] tensor-core prompt attention (head size %d, %d x %d query heads, %d queries, %d cells); GGML_CUDA_AMP_FA=0 turns it off\n",
                (int) D, (int) Hkv, (int) (H/Hkv), (int) T, (int) n_kv);
    }
    return true;
}
