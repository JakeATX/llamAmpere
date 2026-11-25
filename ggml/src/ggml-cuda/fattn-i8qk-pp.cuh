// [#210] I8QK attention with two ping-ponging warp groups: host side, flag and dispatch hook.
// Included by fattn-i8qk.cu after i8qk_launch_attn (it uses that file's helpers, i8qk_smem and launch arguments).
//
// GGML_CUDA_FA_I8QK_PP=1 (opt-in, default off; unset / 0 = the base kernel, nothing changes).
//
// Idea (recovered 10-13 prototype, written against the then v1 kernel <D, PV16 = false>): the base kernel runs
// 1 CTA x 8 warps per SM with 3 __syncthreads around every KV tile, so all 8 warps reach the softmax together and the
// tensor pipe idles there. With warps 0-3 (query rows 0-63) leading and warps 4-7 (rows 64-127) trailing by about one
// softmax, one group's softmax runs under the other group's Q.K / P.V MMAs. K_j and V_j keep one shared buffer each and
// the groups hand them over with named barriers. Every row keeps the base kernel's math in the base order, so the
// output must be bit-identical to i8qk_flash_attn with the same template arguments.
//
// The kernel itself (i8qk_flash_attn_pp<D, PV16, NS>) is not in this file yet: the candidate's attention kernel gained
// PV16, per-half scales (NS), sinks / LSE / per-head masks and partial KV tiles since the prototype, so it has to be
// re-derived from today's i8qk_flash_attn. Until I8QK_PP_KERNEL is 1 the flag only prints one notice and the base
// kernel runs. The launch below already passes the base kernel's exact argument list.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef I8QK_PP_KERNEL
#define I8QK_PP_KERNEL 0
#endif

static bool ggml_cuda_fattn_i8qk_pp() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_PP");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return v;
}

static std::atomic<uint64_t> g_i8qk_pp_fires{0};
extern "C" GGML_BACKEND_API uint64_t ggml_cuda_fattn_i8qk_pp_fire_count(void) {
    return g_i8qk_pp_fires.load(std::memory_order_relaxed);
}

#if !I8QK_PP_KERNEL
// not a template: one notice per process, whatever the number of <D, PV16, NS> instantiations
static void i8qk_pp_no_kernel_notice() {
    static std::atomic<bool> told{false};
    if (!told.exchange(true)) {
        GGML_LOG_WARN("%s: GGML_CUDA_FA_I8QK_PP=1 but the ping-pong kernel is not built in (I8QK_PP_KERNEL=0): base kernel runs\n", __func__);
    }
}
#endif

// Launches the ping-pong kernel in its scope and returns true; false = the caller runs the base kernel.
// Scope: whole 64-key KV tiles, one mask plane, no sinks, no LSE output (the base kernel keeps every other case).
template <int D, bool PV16, int NS>
static bool i8qk_pp_try_launch(const ggml_tensor * dst, const char * Qp, const int8_t * Kq, const float * ksc,
                               const char * Vp, const int64_t v_nb1, const int64_t v_nb2, const uint8_t * flags,
                               const int n_qtiles, const int n_ktiles, float * dstp, const float * sinksp,
                               float * lsep, const int64_t lse_s_q, const int head0, const int heads, const int gqa,
                               const int n_q, const int n_kv, const int n_kv_pad, const float scale_log2,
                               const float * kmean, cudaStream_t stream) {
    const ggml_tensor * mask = dst->src[3];
    const int mask_ne2 = mask ? (int) mask->ne[2] : 1;
    if (!ggml_cuda_fattn_i8qk_pp() || sinksp != nullptr || lsep != nullptr || mask_ne2 != 1 || n_kv % I8QK_BN != 0) {
        return false;
    }
#if I8QK_PP_KERNEL
    const ggml_tensor * Q = dst->src[0];
    const int    id     = ggml_cuda_get_device();
    const size_t nbytes = i8qk_smem<D, NS>::bytes;
    static bool smem_raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_raised[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(i8qk_flash_attn_pp<D, PV16, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes));
        smem_raised[id] = true;
    }
    const int64_t mask_nb2 = mask ? mask->nb[2] : 0;
    const int64_t mask_s1  = mask ? (mask->type == GGML_TYPE_I32 ? -int64_t(mask->nb[1]/sizeof(uint32_t)) : int64_t(mask->nb[1]/sizeof(half))) : 0;
    i8qk_flash_attn_pp<D, PV16, NS><<<dim3(n_qtiles, heads*gqa), i8qk_nthreads, nbytes, stream>>>(
        Qp, Q->nb[1], Q->nb[2], Kq, ksc, Vp, v_nb1, v_nb2,
        mask ? (const half *) mask->data : nullptr, mask_s1, mask_nb2, mask_ne2,
        flags, n_qtiles, n_ktiles, dstp, (int64_t) (dst->nb[1]/sizeof(float)), (int64_t) (dst->nb[2]/sizeof(float)),
        sinksp, lsep, lse_s_q, head0, n_q, n_kv, n_kv_pad, gqa, scale_log2, kmean, 0, 1);
    CUDA_CHECK(cudaGetLastError());
    if (g_i8qk_pp_fires.fetch_add(1, std::memory_order_relaxed) == 0) {
        // printed at the first real launch (never at graph build or reserve)
        fprintf(stderr, "I8QKPP ENGAGED first launch D=%d PV16=%d NS=%d n_q=%d n_kv=%d\n", D, PV16 ? 1 : 0, NS, n_q, n_kv);
    }
    return true;
#else
    GGML_UNUSED(Qp); GGML_UNUSED(Kq); GGML_UNUSED(ksc); GGML_UNUSED(Vp); GGML_UNUSED(v_nb1); GGML_UNUSED(v_nb2);
    GGML_UNUSED(flags); GGML_UNUSED(n_qtiles); GGML_UNUSED(n_ktiles); GGML_UNUSED(dstp); GGML_UNUSED(lse_s_q);
    GGML_UNUSED(head0); GGML_UNUSED(heads); GGML_UNUSED(gqa); GGML_UNUSED(n_q); GGML_UNUSED(n_kv_pad);
    GGML_UNUSED(scale_log2); GGML_UNUSED(kmean); GGML_UNUSED(stream);
    i8qk_pp_no_kernel_notice();
    return false;
#endif
}
