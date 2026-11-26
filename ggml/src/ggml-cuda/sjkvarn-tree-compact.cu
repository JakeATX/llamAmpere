// TREE1SEQ N3/N4: on-stream row compaction for SJ-KVaRN 4/4 and plain-KV tree verify commit.
// Each thread owns fixed byte/word lanes in one tensor region and runs the moves in order,
// so chained in-place moves (dst[m2] == src[m1]) have no cross-thread hazards and need no scratch.

#include "sjkvarn-tree-compact.cuh"
#include "common.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

static constexpr int SJKVARN_TREE_COMPACT_MAX_TENSORS = 256;
static constexpr int SJKVARN_TREE_COMPACT_MAX_MOVES   = 63;

struct sjkvarn_tree_compact_args {
    char   * base[SJKVARN_TREE_COMPACT_MAX_TENSORS];
    uint32_t row_bytes[SJKVARN_TREE_COMPACT_MAX_TENSORS];
    uint32_t src_row[SJKVARN_TREE_COMPACT_MAX_MOVES];
    uint32_t dst_row[SJKVARN_TREE_COMPACT_MAX_MOVES];
    int32_t  n_moves;
};

static_assert(sizeof(sjkvarn_tree_compact_args) <= 4096, "sjkvarn_tree_compact_args exceeds 4096 B CUDA param limit");

static __global__ __launch_bounds__(256, 4) void k_sjkvarn_tree_compact(const sjkvarn_tree_compact_args args) {
    const int      e       = (int) blockIdx.y;
    char         * base    = args.base[e];
    const uint32_t rb      = args.row_bytes[e];
    const int      n_moves = args.n_moves;

    const uint32_t tid    = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = (uint32_t) gridDim.x  * blockDim.x;

    if ((((uintptr_t) base) & 15u) == 0u && (rb & 15u) == 0u) {
        const uint32_t n_vec = rb >> 4;
        if (tid < n_vec) {
            uint4 * vbase = (uint4 *) base;
            for (int m = 0; m < n_moves; ++m) {
                const uint4 * src = vbase + (size_t) args.src_row[m] * n_vec;
                uint4       * dst = vbase + (size_t) args.dst_row[m] * n_vec;
                for (uint32_t q = tid; q < n_vec; q += stride) {
                    dst[q] = src[q];
                }
            }
        }
    } else if ((((uintptr_t) base) & 3u) == 0u && (rb & 3u) == 0u) {
        const uint32_t n_u32 = rb >> 2;
        if (tid < n_u32) {
            uint32_t * wbase = (uint32_t *) base;
            for (int m = 0; m < n_moves; ++m) {
                const uint32_t * src = wbase + (size_t) args.src_row[m] * n_u32;
                uint32_t       * dst = wbase + (size_t) args.dst_row[m] * n_u32;
                for (uint32_t q = tid; q < n_u32; q += stride) {
                    dst[q] = src[q];
                }
            }
        }
    } else {
        if (tid < rb) {
            for (int m = 0; m < n_moves; ++m) {
                const char * src = base + (size_t) args.src_row[m] * rb;
                char       * dst = base + (size_t) args.dst_row[m] * rb;
                for (uint32_t q = tid; q < rb; q += stride) {
                    dst[q] = src[q];
                }
            }
        }
    }
}

bool ggml_backend_cuda_sj_kvarn_compact_rows(
        ggml_backend_t        backend,
        ggml_tensor * const * tensors,
        const size_t        * base_offs,
        const size_t        * row_bytes,
        int                   n_tensors,
        const uint32_t      * src_rows,
        const uint32_t      * dst_rows,
        int                   n_moves) {
    if (!backend || !ggml_backend_is_cuda(backend) || !tensors || !base_offs || !row_bytes ||
            !src_rows || !dst_rows || n_tensors <= 0 ||
            n_moves <= 0 || n_moves > SJKVARN_TREE_COMPACT_MAX_MOVES) {
        return false;
    }

    uint32_t max_row = 0;
    for (int m = 0; m < n_moves; ++m) {
        max_row = std::max(max_row, std::max(src_rows[m], dst_rows[m]));
    }
    if (max_row == UINT32_MAX) {
        return false;
    }

    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_backend_dev_t be_dev = ggml_backend_get_device(backend);
    if (!ctx || !be_dev) {
        return false;
    }

    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(be_dev);

    // validate every tensor before launching any chunk so failures leave device memory untouched
    for (int i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = tensors[i];
        if (!t || !t->data || !t->buffer || ggml_backend_buffer_is_host(t->buffer)) {
            return false;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        if (buft != dev_buft || ggml_backend_buft_get_device(buft) != be_dev) {
            return false;
        }
        const size_t rb = row_bytes[i];
        if (rb == 0 || rb > (size_t) UINT32_MAX) {
            return false;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (base_offs[i] > nbytes || (size_t) max_row + 1u > (nbytes - base_offs[i]) / rb) {
            return false;
        }
    }

    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();

    constexpr uint32_t threads = 256u;

    for (int t0 = 0; t0 < n_tensors; t0 += SJKVARN_TREE_COMPACT_MAX_TENSORS) {
        const int nt = std::min(SJKVARN_TREE_COMPACT_MAX_TENSORS, n_tensors - t0);
        sjkvarn_tree_compact_args args = {};
        args.n_moves = n_moves;
        for (int m = 0; m < n_moves; ++m) {
            args.src_row[m] = src_rows[m];
            args.dst_row[m] = dst_rows[m];
        }

        uint32_t max_work = 1u;
        for (int e = 0; e < nt; ++e) {
            char * base = (char *) tensors[t0 + e]->data + base_offs[t0 + e];
            const uint32_t rb = (uint32_t) row_bytes[t0 + e];
            args.base[e]      = base;
            args.row_bytes[e] = rb;

            uint32_t work = rb;
            if ((((uintptr_t) base) & 15u) == 0u && (rb & 15u) == 0u) {
                work = rb >> 4;
            } else if ((((uintptr_t) base) & 3u) == 0u && (rb & 3u) == 0u) {
                work = rb >> 2;
            }
            max_work = std::max(max_work, work);
        }

        const uint32_t blocks_x = std::min<uint32_t>(32u, std::max<uint32_t>(1u, (max_work + threads - 1u) / threads));
        const dim3 grid(blocks_x, (unsigned) nt);
        k_sjkvarn_tree_compact<<<grid, threads, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
