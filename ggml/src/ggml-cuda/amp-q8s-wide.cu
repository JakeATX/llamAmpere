// The gates of a gated delta net for 9 to 32 columns (see amp-q8s.cuh): the kernel of amp-q8s-kernel.cuh, one block per row and 8 columns.
// 4 warps a block (8 there): the fastest form at every width, its row sums add up in another order (rounding).
#include "amp-q8s.cuh"
#include "amp-q8s-kernel.cuh"
#include "ggml-defaults.h"
#include "q8p.cuh"

#include <atomic>
#include <cstdlib>

// Blocks (x, y): row x of the two matrices, columns 8*y to 8*y + 7. The last group starts at column cols - 8, so that every block has 8
// columns to read; those that the group before it holds are not written again.
template <int W, int B>
__launch_bounds__(32*W, B) static __global__ void amp_q8s_gates_wide_kernel(const amp_q8s_gates_args a, const int cols) {
    const int m = (int) blockIdx.x >= a.rows, row = (int) blockIdx.x - m*a.rows;
    const int c = 8*(int) blockIdx.y, c0 = c + 8 <= cols ? c : cols - 8, col = c0 + (int) threadIdx.x;
    __shared__ float part[W][8];
    float v = amp_q8s_row<8, W>(a.w[m] + (int64_t) row*a.srow[m], a.x + (int64_t) c0*a.sx, a.sx, a.nb, part);
    if (threadIdx.x < 8 && col >= c) {
        v = amp_q8s_opaque(v);
        if (m) {
            v = 1.0f/(1.0f + expf(-v));
        } else {
            v = amp_q8s_opaque(v + a.dt[row]);
            v = amp_q8s_opaque(v > 20.0f ? v : logf(1.0f + expf(v)))*a.a[row];
        }
        a.dst[m][(int64_t) col*a.rows + row] = v;
    }
}

int ggml_cuda_amp_q8s_gates_cols() {
    static const int n = [] {
        const char * e = getenv("GGML_CUDA_AMP_GATES_WIDE");
        return e && e[0] && atoi(e) != 0 && !ggml_defaults_legacy() ? 32 : 8;
    }();
    return n;
}

void ggml_cuda_amp_q8s_gates_wide(const amp_q8s_gates_args & a, const int cols, cudaStream_t stream) {
    GGML_ASSERT(cols > 8 && cols <= 32);
    const dim3 grid(2*a.rows, (cols + 7)/8);
    amp_q8s_gates_wide_kernel<4, 5><<<grid, 128, 0, stream>>>(a, cols);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("[AMP_GATES_WIDE] engaged: gated delta net gates of 9 to 32 columns in one launch (first: 2 x %d rows, K %d, %d columns)\n",
                a.rows, a.nb*32, cols);
    }
}
