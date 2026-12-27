// amp-mtn-kernel.cuh on Q4_K weights packed 16 rows by 256 values (g15-q4u-s4.cuh), see amp-mtn.cuh.
#include "amp-mtn-launch.cuh"
#include "g15-q4u-s4.cuh"

static_assert(amp_mtn::q4_k_packed::BLOCK == G15_Q4U_TILE_BYTES && amp_mtn::q4_k_packed::GROUP == G15_Q4U_TILE_ROWS && G15_Q4U_DM_OFFSET == 2048 && G15_Q4U_M_OFFSET == 2112,
        "packed weights");

void ggml_cuda_amp_mtn_packed_launch(ggml_backend_cuda_context & ctx, amp_mtn::args & a, const bool one, cudaStream_t stream) {
    amp_mtn_columns(a.n, [&](auto nc) {
        constexpr int NC = decltype(nc)::value;
        one ? amp_mtn_launch<amp_mtn::q4_k_packed, NC, 1>(ctx, a, stream) : amp_mtn_launch<amp_mtn::q4_k_packed, NC, amp_mtn::ITEMS>(ctx, a, stream);
    });
}
