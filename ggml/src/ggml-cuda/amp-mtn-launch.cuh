#pragma once
// The launch of amp-mtn-kernel.cuh for the files with its instances: amp-mtn.cu (Q4_K, Q5_K, Q6_K, Q4_0), amp-mtn-packed.cu and amp-mtn-iq4.cu
#include "common.cuh"
#include "amp-mtn-kernel.cuh"
#include "amp-attn.cuh"

#include <algorithm>
#include <type_traits>

// a: everything but blocks, part and count
template <typename T, int NC, int N>
static void amp_mtn_launch(ggml_backend_cuda_context & ctx, amp_mtn::args & a, cudaStream_t stream) {
    constexpr int ST = amp_mtn::STEPS<T, NC>;
    constexpr int smem = (int) sizeof(amp_mtn::smem<T, NC, ST>);
    static_assert(smem <= (int) amp_mtn::SMEM_MAX, "shared memory of a block");
    static constexpr auto kernel = amp_mtn::kernel<T, NC, ST, N>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, smem); // per device
    a.blocks = std::min({ ggml_cuda_info().devices[ctx.device].nsm, a.tiles*(a.K/256), AMP_ATTN_COUNTERS/amp_mtn::NW });
    ggml_cuda_pool_alloc<char> part(ctx.pool(), a.blocks*amp_mtn::part_bytes<NC>);
    a.part  = (float *) part.get();
    a.count = ggml_cuda_amp_attn_counters(ctx);
    amp_mtn::kernel<T, NC, ST, N><<<dim3(a.blocks, 1, 1), dim3(amp_mtn::NT, 1, 1), smem, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

// go(NC) with NC groups of 8 columns
template <typename F> static void amp_mtn_columns(const int n, F && go) {
    switch ((n + 7)/8) {
        case 2:  go(std::integral_constant<int, 2>{}); break;
        case 3:  go(std::integral_constant<int, 3>{}); break;
        case 4:  go(std::integral_constant<int, 4>{}); break;
        case 5:  go(std::integral_constant<int, 5>{}); break;
        case 6:  go(std::integral_constant<int, 6>{}); break;
        case 7:  go(std::integral_constant<int, 7>{}); break;
        case 8:  go(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("amp-mtn: %d rows", n);
    }
}

void ggml_cuda_amp_mtn_packed_launch(ggml_backend_cuda_context & ctx, amp_mtn::args & a, bool one, cudaStream_t stream);
void ggml_cuda_amp_mtn_iq4_xs_launch(ggml_backend_cuda_context & ctx, amp_mtn::args & a, bool one, cudaStream_t stream); // 9 to 32 rows
