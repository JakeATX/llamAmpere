#include "concat.cuh"

#include <climits>
#include <stdint.h>

// contiguous kernels
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE) concat_cont(const T * x,
                                                                             const T * y,
                                                                             T *       dst,
                                                                             int64_t   ne00,
                                                                             int64_t   ne01,
                                                                             int64_t   ne02,
                                                                             int64_t   ne0,
                                                                             int64_t   ne1,
                                                                             int64_t   ne2) {
    static_assert(dim >= 0 && dim <= 2, "dim must be in [0, 2]");

    const int64_t n = ne0 * ne1 * ne2;

    ggml_cuda_pdl_sync();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        if constexpr (dim == 0) {
            const int64_t row = i / ne0;
            const int64_t i0  = i - row * ne0;

            if (i0 < ne00) {
                dst[i] = x[row * ne00 + i0];
            } else {
                dst[i] = y[row * (ne0 - ne00) + (i0 - ne00)];
            }
        } else if constexpr (dim == 1) {
            const int64_t dst_plane  = ne0 * ne1;
            const int64_t src0_plane = ne0 * ne01;
            const int64_t src1_plane = dst_plane - src0_plane;
            const int64_t i2         = i / dst_plane;
            const int64_t i01        = i - i2 * dst_plane;

            if (i01 < src0_plane) {
                dst[i] = x[i2 * src0_plane + i01];
            } else {
                dst[i] = y[i2 * src1_plane + (i01 - src0_plane)];
            }
        } else {
            const int64_t src0_size = ne0 * ne1 * ne02;

            if (i < src0_size) {
                dst[i] = x[i];
            } else {
                dst[i] = y[i - src0_size];
            }
        }
    }
}

template <typename T>
static void concat_cont_cuda(const T * x,
                             const T * y,
                             T *       dst,
                             int64_t   ne00,
                             int64_t   ne01,
                             int64_t   ne02,
                             int64_t   ne0,
                             int64_t   ne1,
                             int64_t   ne2,
                             int       dim,
                             cudaStream_t stream) {
    const int64_t n          = ne0 * ne1 * ne2;
    const int     num_blocks = (n + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;

    if (dim == 0) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(concat_cont<T, 0>, launch_params, x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
        return;
    }
    if (dim == 1) {
        concat_cont<T, 1><<<num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
        return;
    }
    concat_cont<T, 2><<<num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
}

// non-contiguous kernel (slow): copies element (i0, i1, i2, i3) of dst from src0 or src1
template <typename T, int dim>
static __device__ __forceinline__ void concat_non_cont_elem(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3,
           int64_t   i0,
           int64_t   i1,
           int64_t   i2,
           int64_t   i3) {
    static_assert(dim >= 0 && dim <= 3, "dim must be in [0, 3]");

    const T * x;

    if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
        x = (const T *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
    } else {
        if constexpr (dim == 0) {
            x = (const T *)(src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
        } else if constexpr (dim == 1) {
            x = (const T *)(src1 + i3*nb13 + i2*nb12 + (i1 - ne01)*nb11 + i0*nb10);
        } else if constexpr (dim == 2) {
            x = (const T *)(src1 + i3*nb13 + (i2 - ne02)*nb12 + i1*nb11 + i0*nb10);
        } else if constexpr (dim == 3) {
            x = (const T *)(src1 + (i3 - ne03)*nb13 + i2*nb12 + i1*nb11 + i0*nb10);
        }
    }

    T * y = (T *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);

    *y = *x;
}

// one block per (i1, i2, i3) row, threads over i0
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t /*ne1*/,
           int64_t   ne2,
           int64_t   ne3,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    const int64_t i1 = blockIdx.x;

    // gridDim.y and gridDim.z are capped at 65535, loop over the rest of ne2 and ne3
    for (int64_t i3 = blockIdx.z; i3 < ne3; i3 += gridDim.z) {
        for (int64_t i2 = blockIdx.y; i2 < ne2; i2 += gridDim.y) {
            for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
                concat_non_cont_elem<T, dim>(src0, src1, dst, ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03,
                                             nb10, nb11, nb12, nb13, nb0, nb1, nb2, nb3, i0, i1, i2, i3);
            }
        }
    }
}

// rows shorter than a block (e.g. the GDN conv input: 3 state columns ++ 4 new ones per channel,
// where one block per row ran 7 of 256 threads): threads over the flattened (i0, i1) plane so
// blocks are full. Same element mapping, so the output bytes are unchanged.
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont_flat(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t   ne1,
           int64_t   ne2,
           int64_t   ne3,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    const int64_t i  = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;

    if (i >= ne0*ne1) {
        return;
    }

    const int64_t i1 = i / ne0;
    const int64_t i0 = i - i1*ne0;

    // gridDim.y and gridDim.z are capped at 65535, loop over the rest of ne2 and ne3
    for (int64_t i3 = blockIdx.z; i3 < ne3; i3 += gridDim.z) {
        for (int64_t i2 = blockIdx.y; i2 < ne2; i2 += gridDim.y) {
            concat_non_cont_elem<T, dim>(src0, src1, dst, ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03,
                                         nb10, nb11, nb12, nb13, nb0, nb1, nb2, nb3, i0, i1, i2, i3);
        }
    }
}

// dim-0 concat whose src1 is a transposed view (the GDN conv input: conv state ++ transpose(qkv)). The kernels above
// run threads along dst's i0, which reads src1 with a row stride per thread (one 32-byte sector per 4-byte element).
// Here a block reads a 32 x 32 tile along src1's contiguous i1 into shared memory and writes it along dst's contiguous
// i0. Same element mapping (i0 < ne00 from src0, the rest from src1), so the output bytes are unchanged.
// Opt-in: GGML_CUDA_CONCAT_TILE=1.
#define CUDA_CONCAT_TILE      32
#define CUDA_CONCAT_TILE_ROWS 8

static bool concat_tile_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_CONCAT_TILE");
        return e != nullptr && atoi(e) != 0;
    }();
    return enabled;
}

template <typename T>
static __global__ void __launch_bounds__(CUDA_CONCAT_TILE*CUDA_CONCAT_TILE_ROWS)
    concat_dim0_tile(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne0,
           int64_t   ne1,
           int64_t   ne2,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    __shared__ T tile[CUDA_CONCAT_TILE][CUDA_CONCAT_TILE + 1];

    const int64_t i3  = blockIdx.z / ne2;
    const int64_t i2  = blockIdx.z - i3*ne2;
    const int64_t i0b = (int64_t) blockIdx.x*CUDA_CONCAT_TILE;
    const int64_t i1b = (int64_t) blockIdx.y*CUDA_CONCAT_TILE;

    // read: threadIdx.x along i1
    const int64_t i1 = i1b + threadIdx.x;
    for (int r = threadIdx.y; r < CUDA_CONCAT_TILE; r += CUDA_CONCAT_TILE_ROWS) {
        const int64_t i0 = i0b + r;
        if (i0 < ne0 && i1 < ne1) {
            const char * x = i0 < ne00 ? src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00
                                       : src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10;
            tile[r][threadIdx.x] = *(const T *) x;
        }
    }

    __syncthreads();

    // write: threadIdx.x along i0
    const int64_t j0 = i0b + threadIdx.x;
    for (int r = threadIdx.y; r < CUDA_CONCAT_TILE; r += CUDA_CONCAT_TILE_ROWS) {
        const int64_t j1 = i1b + r;
        if (j0 < ne0 && j1 < ne1) {
            *(T *)(dst + i3*nb3 + i2*nb2 + j1*nb1 + j0*nb0) = tile[threadIdx.x][r];
        }
    }
}

template <typename T>
static void concat_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int dim, cudaStream_t stream) {
    if (dim != 3 && ggml_is_contiguous_to_3(src0) && ggml_is_contiguous_to_3(src1)) {
        const T * src0_d = (const T *) src0->data;
        const T * src1_d = (const T *) src1->data;
        T *       dst_d  = (T *) dst->data;

        // fork INKPF3: dim 0/1 with fully contiguous inputs: fold ne[3] into the plane count, one launch instead of one
        // per i3 (Inkling's 4/4 D128 Q pack [256, 2g, P, T] launched T kernels per full-attention visit). The flat kernel
        // indexes planes only, so this is the same copy. GGML_CUDA_CONCAT_FOLD=0 = the per-i3 loop.
        static const bool fold = [] { const char * e = getenv("GGML_CUDA_CONCAT_FOLD"); return !e || atoi(e) != 0; }();
        if (fold && dim < 2 && dst->ne[3] > 1 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
                dst->ne[0]*dst->ne[1]*dst->ne[2]*dst->ne[3] <= (int64_t) INT_MAX) {
            concat_cont_cuda(src0_d, src1_d, dst_d,
                    ggml_row_size(src0->type, src0->ne[0])/sizeof(T), src0->ne[1], src0->ne[2]*src0->ne[3],
                    ggml_row_size(dst->type, dst->ne[0])/sizeof(T),  dst->ne[1],  dst->ne[2]*dst->ne[3], dim, stream);
            return;
        }

        for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
            concat_cont_cuda(
                    src0_d + i3*(src0->nb[3] / sizeof(T)),
                    src1_d + i3*(src1->nb[3] / sizeof(T)),
                    dst_d  + i3*( dst->nb[3] / sizeof(T)),
                    ggml_row_size(src0->type, src0->ne[0])/sizeof(T), src0->ne[1], src0->ne[2],
                    ggml_row_size(dst->type, dst->ne[0])/sizeof(T),  dst->ne[1],  dst->ne[2], dim, stream);
        }
    } else if (dim == 3 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const size_t size0 = ggml_nbytes(src0);
        const size_t size1 = ggml_nbytes(src1);

        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream));
    } else {
        GGML_ASSERT(!ggml_is_quantized(src0->type));

        const bool flat = dst->ne[0] < CUDA_CONCAT_BLOCK_SIZE;

        // a transposed 4-byte src1 (contiguous along i1, strided along i0) with rows long enough for the tile kernel
        const int64_t n_tile0 = (dst->ne[0] + CUDA_CONCAT_TILE - 1) / CUDA_CONCAT_TILE;
        const int64_t n_tile1 = (dst->ne[1] + CUDA_CONCAT_TILE - 1) / CUDA_CONCAT_TILE;
        if (dim == 0 && !flat && sizeof(T) == 4 && concat_tile_enabled() && src1->nb[1] == sizeof(T) && src1->nb[0] > sizeof(T) &&
            n_tile0 <= INT_MAX && n_tile1 <= 65535 && dst->ne[2]*dst->ne[3] <= 65535) {
            const dim3 grid_tile((unsigned) n_tile0, (unsigned) n_tile1, (unsigned) (dst->ne[2]*dst->ne[3]));
            const dim3 block_tile(CUDA_CONCAT_TILE, CUDA_CONCAT_TILE_ROWS, 1);
            concat_dim0_tile<T><<<grid_tile, block_tile, 0, stream>>>(
                (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                src0->ne[0], dst->ne[0], dst->ne[1], dst->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            return;
        }
        const int64_t n_flat = (dst->ne[0]*dst->ne[1] + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;
        const dim3 grid_dim((unsigned) (flat ? n_flat : dst->ne[1]),
                            (unsigned) std::min<int64_t>(dst->ne[2], 65535),
                            (unsigned) std::min<int64_t>(dst->ne[3], 65535));
        auto launch_kernel = [&](auto dim) {
            auto kernel = flat ? concat_non_cont_flat<T, dim> : concat_non_cont<T, dim>;
            kernel<<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
        };
        switch (dim) {
            case 0:
                launch_kernel(std::integral_constant<int, 0>{});
                break;
            case 1:
                launch_kernel(std::integral_constant<int, 1>{});
                break;
            case 2:
                launch_kernel(std::integral_constant<int, 2>{});
                break;
            case 3:
                launch_kernel(std::integral_constant<int, 3>{});
                break;
            default:
                GGML_ABORT("Invalid dim: %d", dim);
        }
    }
}

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    cudaStream_t stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    GGML_ASSERT(src0->type == src1->type);
    GGML_ASSERT(dst->type  == src0->type);

    if (ggml_is_quantized(src0->type)) {
        if (dim == 3) {
            GGML_ASSERT(ggml_is_contiguous(src0));
            GGML_ASSERT(ggml_is_contiguous(src1));
        } else {
            GGML_ASSERT(ggml_is_contiguous_to_3(src0));
            GGML_ASSERT(ggml_is_contiguous_to_3(src1));
        }
        GGML_ASSERT(src0->ne[0] % ggml_blck_size(src0->type) == 0);
        GGML_ASSERT(src1->ne[0] % ggml_blck_size(src1->type) == 0);

        // if first 3 dimensions are contiguous and ne[0] is multiple of the block size we can concat both tensors as byte tensors
        concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
    } else {
        GGML_ASSERT(ggml_blck_size(src0->type) == 1);

        switch (ggml_type_size(src0->type)) {
            case 1:
                concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
                break;
            case 2:
                concat_cuda<uint16_t>(src0, src1, dst, dim, stream);
                break;
            case 4:
                concat_cuda<uint32_t>(src0, src1, dst, dim, stream);
                break;
            case 8:
                concat_cuda<uint64_t>(src0, src1, dst, dim, stream);
                break;
            default:
                GGML_ABORT("Unsupported type size: %zu", ggml_type_size(src0->type));
        }
    }
}
