// amp-mtn-kernel.cuh on IQ4_XS weights, see amp-mtn.cuh: the checks of several users' drafts on models like Gemma 4 31B IQ4_XS.
#include "amp-mtn-launch.cuh"
#include "amp-mm2-kernel.cuh"

namespace amp_mtn {
// 8 bytes with d as F16 and eight 6-bit scales, 128 bytes of indices into the table of IQ4_NL: byte l of block i of 16 holds those of the values 32*i + l and
// 32*i + 16 + l. A superblock begins at a multiple of 8, `at` in the first word of 16 bytes
struct iq4_xs {
    static constexpr int  BLOCK = 136, STRIDE = 144, PIECES = STRIDE/16;
    static constexpr int  H = 1, GROUP = 1;
    static constexpr bool MINS = false, PAIRS = false, SIGNED = true, ALIGNED = false, EVEN_ODD = false;
    struct state { const char * x[2]; };

    AMP_MM_FN void scales(char * x, float (*dx)[4], const uint32_t at) {
        const uint2 u = *(const uint2 *) (x + at);
        const float d = amp_mm_half0(u.x);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int s = (int) (((u.y >> (4*i)) & 15) | (((u.x >> (16 + 2*i)) & 3) << 4)) - 32;
            dx[i >> 2][i & 3] = d*(float) s; // exact: 6 + 11 bits
        }
    }
    AMP_MM_FN void begin(state & s, const char * x, const int half, const uint32_t at0, const uint32_t at1) {
        const int g = (threadIdx.x & 31) >> 2, q = threadIdx.x & 3;
        s.x[0] = x + g*STRIDE       + at0 + 8 + 64*half + 4*q;
        s.x[1] = x + (g + 8)*STRIDE + at1 + 8 + 64*half + 4*q;
    }
    AMP_MM_FN void frag(uint32_t (&f)[4], state & s, const int j, const int p) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            amp_mm2::iq4_values(f[r], f[r + 2], *(const uint32_t *) (s.x[r] + 32*(j & 1) + 16*p));
        }
    }
};
static_assert(iq4_xs::BLOCK == sizeof(block_iq4_xs), "weight blocks");
} // namespace amp_mtn

void ggml_cuda_amp_mtn_iq4_xs_launch(ggml_backend_cuda_context & ctx, amp_mtn::args & a, const bool one, cudaStream_t stream) {
    const auto go = [&](auto nc) {
        constexpr int NC = decltype(nc)::value;
        one ? amp_mtn_launch<amp_mtn::iq4_xs, NC, 1>(ctx, a, stream) : amp_mtn_launch<amp_mtn::iq4_xs, NC, amp_mtn::ITEMS>(ctx, a, stream);
    };
    switch ((a.n + 7)/8) { // up to 32 rows, prompts have kernels of their own
        case 2:  go(std::integral_constant<int, 2>{}); break;
        case 3:  go(std::integral_constant<int, 3>{}); break;
        case 4:  go(std::integral_constant<int, 4>{}); break;
        default: GGML_ABORT("amp-mtn: %d rows of IQ4_XS weights", a.n);
    }
}
