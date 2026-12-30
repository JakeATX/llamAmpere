// MoE cache / table / grouped / D1 / SW / hitg / list / sum MMVQ kernels and host wrappers.
// Split from mmvq.cu for parallel CUDA compilation.

#include "mmvq_internal.cuh"


#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// fork: keep each route's DP4A sequence while sharing the weight decoder across routes.
template<ggml_type type, int cols>
static __device__ __forceinline__ void moe_grouped_dot(
        const void * weights, const block_q8_1 * const (&y)[cols], const int kbx, const int iqs,
        float (&dots)[cols]) {
    int sumi[cols] = {};
    if constexpr (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * w = (const block_iq3_s *) weights + kbx;
        const int2 packed = make_int2(get_int_b2(w->qs, iqs), get_int_b2(w->qs, iqs + 1));
        const uint8_t * qs = (const uint8_t *) &packed;
        const int qh = w->qh[iqs/2];
        const int packed_signs = get_int_b2(w->signs, iqs/2);
        const uint8_t * signs = (const uint8_t *) &packed_signs;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const int lo = iq3s_grid[qs[l]     | ((qh << (8 - l)) & 0x100)];
            const int hi = iq3s_grid[qs[l + 1] | ((qh << (7 - l)) & 0x100)];
            const int s0 = __vcmpne4(((signs[l/2] & 0x03) << 7) | ((signs[l/2] & 0x0C) << 21), 0);
            const int s1 = __vcmpne4(((signs[l/2] & 0x30) << 3) | ((signs[l/2] & 0xC0) << 17), 0);
            const int v0 = __vsub4(lo ^ s0, s0);
            const int v1 = __vsub4(hi ^ s1, s1);
#pragma unroll
            for (int col = 0; col < cols; ++col) {
                sumi[col] = ggml_cuda_dp4a(v0, get_int_b4(y[col][iqs/2].qs, l), sumi[col]);
                sumi[col] = ggml_cuda_dp4a(v1, get_int_b4(y[col][iqs/2].qs, l + 1), sumi[col]);
            }
        }
        const int scale = 1 + 2*((w->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            sumi[col] *= scale;
            const float d = __half2float(w->d) * __low2float(y[col][iqs/2].ds);
            dots[col] = d * sumi[col];
        }
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        const block_iq4_nl * w = (const block_iq4_nl *) weights + kbx;
#pragma unroll
        for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
            const int2 v = get_int_from_table_16(get_int_b2(w->qs, iqs + l), kvalues_iq4nl);
#pragma unroll
            for (int col = 0; col < cols; ++col) {
                const int * q8 = (const int *) y[col]->qs + iqs;
                sumi[col] = ggml_cuda_dp4a(v.x, q8[l], sumi[col]);
                sumi[col] = ggml_cuda_dp4a(v.y, q8[l + 4], sumi[col]);
            }
        }
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            const float d = __half2float(w->d) * __low2float(y[col]->ds);
            dots[col] = d * sumi[col];
        }
    } else {
        static_assert(type == GGML_TYPE_Q2_0, "unsupported grouped MoE type");
        const block_q2_0 * w = (const block_q2_0 *) weights + kbx;
        const int16_t * qs = (const int16_t *) w->qs + iqs*4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            const int qx = __byte_perm(qe, qo, 0x5140);
            const int qy = __byte_perm(qe, qo, 0x7362);
#pragma unroll
            for (int col = 0; col < cols; ++col) {
                sumi[col] = ggml_cuda_dp4a(get_int_b4(y[col][iqs].qs, 2*j), qx, sumi[col]);
                sumi[col] = ggml_cuda_dp4a(get_int_b4(y[col][iqs].qs, 2*j + 1), qy, sumi[col]);
            }
        }
        const float d2 = w->d;
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            const float d8 = __low2float(y[col][iqs].ds);
            dots[col] = d2 * d8 * sumi[col];
        }
    }
}

template<ggml_type type, int cols, bool fused>
static __device__ __forceinline__ void moe_grouped_rows(
        const void * weights, const void * gate, const block_q8_1 * act, const int * members,
        float * dst, const int n_in, const int n_out, const int n_ids, const int channels) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int row0 = 8*blockIdx.x + 2*threadIdx.y;
    const int stride_y = GGML_PAD(n_in, MATRIX_ROW_PADDING) / QK8_1;
    const block_q8_1 * y[cols];
#pragma unroll
    for (int col = 0; col < cols; ++col) {
        const int route = members[col];
        y[col] = act + (int64_t)((route / n_ids)*channels + (route % n_ids) % channels)*stride_y;
    }
    float sums[2][cols] = {};
    float gates[2][cols] = {};
    for (int k = threadIdx.x / (qi/vdr); k < n_in/qk; k += vdr*32/qi) {
        const block_q8_1 * yk[cols];
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            yk[col] = y[col] + k*(qk/QK8_1);
        }
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            if (row0 + row < n_out) {
                float dots[cols];
                const int kbx = (row0 + row)*(n_in/qk) + k;
                const int iqs = vdr*(threadIdx.x % (qi/vdr));
                moe_grouped_dot<type, cols>(weights, yk, kbx, iqs, dots);
#pragma unroll
                for (int col = 0; col < cols; ++col) {
                    sums[row][col] += dots[col];
                }
                if constexpr (fused) {
                    moe_grouped_dot<type, cols>(gate, yk, kbx, iqs, dots);
#pragma unroll
                    for (int col = 0; col < cols; ++col) {
                        gates[row][col] += dots[col];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int row = 0; row < 2; ++row) {
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            sums[row][col] = warp_reduce_sum<32>(sums[row][col]);
            if constexpr (fused) {
                gates[row][col] = warp_reduce_sum<32>(gates[row][col]);
            }
        }
    }
    if (threadIdx.x < 2 && row0 + (int)threadIdx.x < n_out) {
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            float result = sums[threadIdx.x][col];
            if constexpr (fused) {
                result *= ggml_cuda_op_silu_single(gates[threadIdx.x][col]);
            }
            dst[members[col]*n_out + row0 + threadIdx.x] = result;
        }
    }
}

template<ggml_type type, bool fused>
__launch_bounds__(128, 1)
static __global__ void mul_mat_vec_q_moe_grouped(
        const void * const * table, const void * const * gate_table, const block_q8_1 * act,
        const int32_t * ids, float * dst, const int n_in, const int n_out,
        const int n_ids, const int tokens, const int channels, const int ids_stride) {
    __shared__ int selected[320];
    __shared__ int members[320];
    __shared__ int count;
    ggml_cuda_pdl_sync();
    const int tid = threadIdx.y*32 + threadIdx.x;
    const int routes = n_ids*tokens;
    for (int r = tid; r < routes; r += 128) {
        selected[r] = ids[(int64_t)(r / n_ids)*ids_stride + r % n_ids];
    }
    __syncthreads();
    if (tid == 0) {
        count = 0;
        bool leader = true;
        for (int r = 0; r < (int)blockIdx.y; ++r) {
            leader &= selected[r] != selected[blockIdx.y];
        }
        if (leader) {
            for (int r = blockIdx.y; r < routes; ++r) {
                if (selected[r] == selected[blockIdx.y]) {
                    members[count++] = r;
                }
            }
        }
    }
    __syncthreads();
    if (count == 0) {
        ggml_cuda_pdl_lc();
        return;
    }
    const void * weights = table[selected[blockIdx.y]];
    const void * gate = fused ? gate_table[selected[blockIdx.y]] : nullptr;
    for (int first = 0; first < count; first += 4) {
        const int left = count - first;
        if (left >= 4) {
            moe_grouped_rows<type, 4, fused>(weights, gate, act, members + first, dst, n_in, n_out, n_ids, channels);
        } else if (left == 3) {
            moe_grouped_rows<type, 3, fused>(weights, gate, act, members + first, dst, n_in, n_out, n_ids, channels);
        } else if (left == 2) {
            moe_grouped_rows<type, 2, fused>(weights, gate, act, members + first, dst, n_in, n_out, n_ids, channels);
        } else {
            moe_grouped_rows<type, 1, fused>(weights, gate, act, members + first, dst, n_in, n_out, n_ids, channels);
        }
    }
    ggml_cuda_pdl_lc();
}

static __global__ void moe_grouped_check(const uint32_t * reference, const uint32_t * actual, const int count) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < count && reference[i] != actual[i]) {
        printf("grouped MoE bit mismatch: index=%d reference=%08x actual=%08x\n", i, reference[i], actual[i]);
        asm volatile("trap;");
    }
}
#endif


#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// [VBEAT D1] Decode-once expert kernel for the device expert table path (GGML_MOE_MMV_D1).
// One block covers c_warps*c_rows rows of ONE distinct expert. Each warp owns c_rows rows and computes every
// token routed to that expert from the same weight loads: the per-token dot calls are unrolled over a compile-time
// member count with no stores between them, so the compiler loads and decodes each weight chunk once.
// Per (token, row) the lane's k blocks, their order, the dot function and the shuffle reduction are those of
// mul_mat_vec_q_moe, so every output is bitwise the same (check mode GGML_MOE_MMV_D1=check proves it in place).
// c_smem: the IQ2/IQ3 codebook is read from the block's shared-memory copy (same values and the same _impl dot
// function the global-table path calls, so the result does not change).
template <ggml_type type, int c_rows, int cols, bool c_smem>
static __device__ __forceinline__ float moe_d1_dot(const uint32_t * grid_s, const void * vbq, const block_q8_1 * bq8,
        const int kbx, const int iqs) {
    if constexpr (c_smem && type == GGML_TYPE_IQ3_XXS) {
        return vec_dot_iq3_xxs_q8_1_impl(grid_s, vbq, bq8, kbx, iqs);
    } else if constexpr (c_smem && type == GGML_TYPE_IQ3_S) {
        return vec_dot_iq3_s_q8_1_impl(grid_s, vbq, bq8, kbx, iqs);
    } else if constexpr (c_smem && type == GGML_TYPE_IQ2_XXS) {
        return vec_dot_iq2_xxs_q8_1_impl((const uint2 *) grid_s, vbq, bq8, kbx, iqs);
    } else if constexpr (c_smem && type == GGML_TYPE_IQ2_XS) {
        return vec_dot_iq2_xs_q8_1_impl((const uint2 *) grid_s, vbq, bq8, kbx, iqs);
    } else if constexpr (c_smem && type == GGML_TYPE_IQ2_S) {
        return vec_dot_iq2_s_q8_1_impl((const uint2 *) grid_s, vbq, bq8, kbx, iqs);
    } else {
        GGML_UNUSED(grid_s);
        constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
        return vec_dot_q_cuda(vbq, bq8, kbx, iqs);
    }
}

template <ggml_type type, int c_rows, int cols, bool c_smem>
static __device__ __forceinline__ void moe_d1_rows(
        const void * vx, const block_q8_1 * const (&y)[4], float * const (&out)[4],
        const int row0, const int nrows_x, const int blocks_per_row_x, const int stride_row_x, const uint32_t * grid_s) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int kbx_offset = row0*stride_row_x;
    float tmp[cols][c_rows];
#pragma unroll
    for (int c = 0; c < cols; ++c) {
#pragma unroll
        for (int i = 0; i < c_rows; ++i) {
            tmp[c][i] = 0.0f;
        }
    }
    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));
#pragma unroll
        for (int i = 0; i < c_rows; ++i) {
            if (row0 + i < nrows_x) {
#pragma unroll
                for (int c = 0; c < cols; ++c) {
                    tmp[c][i] += moe_d1_dot<type, c_rows, cols, c_smem>(grid_s, vx, &y[c][kby],
                            kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < cols; ++c) {
#pragma unroll
        for (int i = 0; i < c_rows; ++i) {
            tmp[c][i] = warp_reduce_sum<warp_size>(tmp[c][i]);
        }
    }
#pragma unroll
    for (int i = 0; i < c_rows; ++i) {
        if (threadIdx.x == i && row0 + i < nrows_x) {
#pragma unroll
            for (int c = 0; c < cols; ++c) {
                out[c][row0 + i] = tmp[c][i];
            }
        }
    }
}

// fork: skipped bank routes own the same output rows as the computed routes.
template <int rows_per_block>
static __device__ __forceinline__ void moe_bank_zero_routes(uint64_t mask, float * dst,
        int nrows, int n_ids, int stride_col, int stride_channel) {
    const int thread = threadIdx.y*blockDim.x + threadIdx.x;
    for (int i = thread; i < rows_per_block; i += blockDim.x*blockDim.y) {
        const int row = blockIdx.x*rows_per_block + i;
        if (row >= nrows) { continue; }
        uint64_t left = mask;
        while (left) {
            const int route = __ffsll((long long) left) - 1;
            left &= left - 1;
            dst[(route % n_ids)*stride_channel + (route / n_ids)*stride_col + row] = 0.0f;
        }
    }
}

// Grid: (row tiles, n_ids*n_tokens routes in token-major order). Every warp reads the route list itself (at most 64
// routes, two per lane) and ballots for the routes that share this block's expert; only the block of the expert's
// first route works, so no shared memory and no block barrier are needed. Members run in token order, c_group at a
// time. The register budget is set by the widest member count compiled in, so c_group 2 (most experts have one or
// two routes at width 5) keeps the whole kernel inside the 80-register cap without the spills c_group 4 shows.
template <ggml_type type, int c_warps, int c_rows, int c_group, bool c_smem>
__launch_bounds__(c_warps*32, 768/(c_warps*32))
static __global__ void mul_mat_vec_q_moe_d1(
        const void * const * table, const block_q8_1 * vy, const int32_t * ids, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int act_channels,
        const int stride_col_y, const int stride_channel_y, const int stride_col_dst, const int stride_channel_dst,
        const int n_ids, const int n_tokens, const int ids_stride,
        const uint8_t * route_hot, const int route_want_hot, const void * bank_zero) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int routes = n_ids*n_tokens;
    const int q = blockIdx.y;
    const int r0 = threadIdx.x;
    const int r1 = threadIdx.x + 32;
    ggml_cuda_pdl_sync();
    const int e0 = r0 < routes ? ids[(r0 / n_ids)*ids_stride + r0 % n_ids] : -1;
    const int e1 = r1 < routes ? ids[(r1 / n_ids)*ids_stride + r1 % n_ids] : -1;
    const int me = __shfl_sync(0xffffffff, q < 32 ? e0 : e1, q & 31);
    const uint64_t mask = (uint64_t) __ballot_sync(0xffffffff, e0 == me) |
                          ((uint64_t) __ballot_sync(0xffffffff, e1 == me) << 32);
    if ((mask & ((1ull << q) - 1)) != 0) {
        return; // not the expert's first route: that block computes this route
    }
    if (route_hot != nullptr) {
        // the residency flag belongs to the expert, so the plain kernel filters all of its routes the same way
        if ((route_hot[me] != 0) != (route_want_hot != 0)) {
            return;
        }
        if (bank_zero && table[me] == moe_bz(bank_zero)) {
            if (moe_bz_write(bank_zero)) moe_bank_zero_routes<c_warps*c_rows>(mask, dst, nrows_x, n_ids, stride_col_dst, stride_channel_dst);
            return;
        }
    }
    // every early return above is the same for the whole block (all warps read the same route list)
    constexpr bool use_smem = c_smem && ggml_cuda_mmvq_smem_grid_type(type);
    constexpr int  smem_n   = type == GGML_TYPE_IQ3_XXS ? 256 : type == GGML_TYPE_IQ3_S ? 512 :
                              type == GGML_TYPE_IQ2_XXS ? 512 : type == GGML_TYPE_IQ2_XS ? 1024 : 2048;
    [[maybe_unused]] __shared__ uint32_t grid_s[use_smem ? smem_n : 1];
    if constexpr (use_smem) {
        const uint32_t * grid_g = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : type == GGML_TYPE_IQ3_S ? iq3s_grid :
                                  type == GGML_TYPE_IQ2_XXS ? (const uint32_t *) iq2xxs_grid :
                                  type == GGML_TYPE_IQ2_XS  ? (const uint32_t *) iq2xs_grid : (const uint32_t *) iq2s_grid;
        for (int i = threadIdx.y*32 + threadIdx.x; i < smem_n; i += c_warps*32) {
            grid_s[i] = grid_g[i];
        }
        __syncthreads();
    }
    const int row0 = (blockIdx.x*c_warps + threadIdx.y)*c_rows;
    if (row0 >= nrows_x) {
        return;
    }
    const void * vx = table[me];
    const int blocks_per_row_x = ncols_x / qk;
    uint64_t left = mask;
    while (left != 0) {
        const block_q8_1 * y[4];
        float * out[4];
        int n = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < c_group && left != 0) {
                const int r = __ffsll((long long) left) - 1;
                left &= left - 1;
                const int t = r / n_ids;
                const int k = r - t*n_ids;
                y[j]   = vy + (k % act_channels)*stride_channel_y + t*stride_col_y;
                out[j] = dst + k*stride_channel_dst + t*stride_col_dst;
                ++n;
            } else {
                y[j]   = vy;
                out[j] = dst;
            }
        }
        if (c_group >= 4 && n == 4) {
            moe_d1_rows<type, c_rows, c_group >= 4 ? 4 : 1, use_smem>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, grid_s);
        } else if (c_group >= 3 && n == 3) {
            moe_d1_rows<type, c_rows, c_group >= 3 ? 3 : 1, use_smem>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, grid_s);
        } else if (c_group >= 2 && n == 2) {
            moe_d1_rows<type, c_rows, c_group >= 2 ? 2 : 1, use_smem>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, grid_s);
        } else {
            moe_d1_rows<type, c_rows, 1, use_smem>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, grid_s);
        }
    }
    ggml_cuda_pdl_lc();
}

template <ggml_type type, int c_warps, int c_rows, int c_group, bool c_smem = false>
static void moe_d1_launch(const void * const * table, const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens, int64_t channels, int64_t ids_stride,
        const uint8_t * route_hot, int route_want_hot, cudaStream_t stream) {
    const int s11 = (int) (GGML_PAD(n_in, MATRIX_ROW_PADDING) / QK8_1);
    const int stride_row_x = (int) (ggml_row_size(type, n_in) / ggml_type_size(type));
    constexpr int rows_per_block = c_warps*c_rows;
    const ggml_cuda_kernel_launch_params params(dim3((n_out + rows_per_block - 1)/rows_per_block, n_ids*n_tokens),
            dim3(32, c_warps), 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_moe_d1<type, c_warps, c_rows, c_group, c_smem>, params, table, (const block_q8_1 *) act_q8,
            ids, dst, (int) n_in, (int) n_out, stride_row_x, (int) channels, (int) channels*s11, s11,
            (int) (n_ids*n_out), (int) n_out, (int) n_ids, (int) n_tokens, (int) ids_stride, route_hot, route_want_hot,
            moe_bank_zero_cur());
}

// [MOEGAP DOWNSW] Sub-warp rows for the expert down projection (GGML_MOE_DOWN_SW). Its rows are short (the
// expert's hidden width), so one warp per row leaves lanes idle: IQ4_NL at 640 columns is 2 passes with 32 then 8 lanes
// busy. Instead of one warp per row, each row gets a few lanes; our implementation keeps our arithmetic bit for
// bit: each of the c_lanes lanes of a group stands in for 32/c_lanes lanes of the plain kernel ("virtual lanes"),
// accumulates their partial sums in the same order, then runs the same xor butterfly (the steps that cross virtual
// lanes are done in registers, the rest by shuffles within the group). Float addition is commutative, so every
// partial sum, and therefore the output, has the same bits as moe_d1_rows / the plain kernel.
template <ggml_type type, int c_lanes, int c_rows, int cols>
static __device__ __forceinline__ void moe_sw_rows(
        const void * vx, const block_q8_1 * const (&y)[4], float * const (&out)[4],
        const int row0, const int nrows_x, const int blocks_per_row_x, const int stride_row_x) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr int VL = warp_size / c_lanes;
    static_assert(c_lanes >= 2 && c_lanes <= 32 && warp_size % c_lanes == 0 && c_rows <= c_lanes, "bad sub-warp shape");
    const int p = threadIdx.x % c_lanes;
    const int kbx_offset = row0*stride_row_x;
    float tmp[VL][cols][c_rows];
#pragma unroll
    for (int j = 0; j < VL; ++j) {
#pragma unroll
        for (int c = 0; c < cols; ++c) {
#pragma unroll
            for (int i = 0; i < c_rows; ++i) {
                tmp[j][c][i] = 0.0f;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < VL; ++j) {
        const int v = p + c_lanes*j;   // the plain kernel's lane this register set stands for
        for (int kbx = v / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (v % (qi/vdr));
#pragma unroll
            for (int i = 0; i < c_rows; ++i) {
                if (row0 + i < nrows_x) {
#pragma unroll
                    for (int c = 0; c < cols; ++c) {
                        tmp[j][c][i] += moe_d1_dot<type, c_rows, cols, false>(nullptr, vx, &y[c][kby],
                                kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }
    // butterfly steps 16 .. c_lanes: partner lane v ^ o is virtual set j ^ (o / c_lanes) of this lane
#pragma unroll
    for (int o = warp_size/2; o >= c_lanes; o >>= 1) {
        float nt[VL][cols][c_rows];
#pragma unroll
        for (int j = 0; j < VL; ++j) {
#pragma unroll
            for (int c = 0; c < cols; ++c) {
#pragma unroll
                for (int i = 0; i < c_rows; ++i) {
                    nt[j][c][i] = tmp[j][c][i] + tmp[j ^ (o / c_lanes)][c][i];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < VL; ++j) {
#pragma unroll
            for (int c = 0; c < cols; ++c) {
#pragma unroll
                for (int i = 0; i < c_rows; ++i) {
                    tmp[j][c][i] = nt[j][c][i];
                }
            }
        }
    }
    // steps below c_lanes stay inside the aligned group
#pragma unroll
    for (int o = c_lanes/2; o > 0; o >>= 1) {
#pragma unroll
        for (int c = 0; c < cols; ++c) {
#pragma unroll
            for (int i = 0; i < c_rows; ++i) {
                tmp[0][c][i] += __shfl_xor_sync(0xffffffff, tmp[0][c][i], o, warp_size);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < c_rows; ++i) {
        if (p == i && row0 + i < nrows_x) {
#pragma unroll
            for (int c = 0; c < cols; ++c) {
                out[c][row0 + i] = tmp[0][c][i];
            }
        }
    }
}

// Grid and route grouping as mul_mat_vec_q_moe_d1; a warp covers (32/c_lanes)*c_rows rows.
template <ggml_type type, int c_warps, int c_lanes, int c_rows, int c_group>
__launch_bounds__(c_warps*32, 768/(c_warps*32))
static __global__ void mul_mat_vec_q_moe_sw(
        const void * const * table, const block_q8_1 * vy, const int32_t * ids, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int act_channels,
        const int stride_col_y, const int stride_channel_y, const int stride_col_dst, const int stride_channel_dst,
        const int n_ids, const int n_tokens, const int ids_stride,
        const uint8_t * route_hot, const int route_want_hot, const void * bank_zero) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int rows_per_warp = (32/c_lanes)*c_rows;
    const int routes = n_ids*n_tokens;
    const int q = blockIdx.y;
    const int r0 = threadIdx.x;
    const int r1 = threadIdx.x + 32;
    ggml_cuda_pdl_sync();
    const int e0 = r0 < routes ? ids[(r0 / n_ids)*ids_stride + r0 % n_ids] : -1;
    const int e1 = r1 < routes ? ids[(r1 / n_ids)*ids_stride + r1 % n_ids] : -1;
    const int me = __shfl_sync(0xffffffff, q < 32 ? e0 : e1, q & 31);
    const uint64_t mask = (uint64_t) __ballot_sync(0xffffffff, e0 == me) |
                          ((uint64_t) __ballot_sync(0xffffffff, e1 == me) << 32);
    if ((mask & ((1ull << q) - 1)) != 0) {
        return;
    }
    if (route_hot != nullptr && (route_hot[me] != 0) != (route_want_hot != 0)) {
        return;
    }
    if (route_hot != nullptr && bank_zero && table[me] == moe_bz(bank_zero)) {
        if (moe_bz_write(bank_zero)) moe_bank_zero_routes<c_warps*rows_per_warp>(mask, dst, nrows_x, n_ids, stride_col_dst, stride_channel_dst);
        return;
    }
    const int wrow0 = (blockIdx.x*c_warps + threadIdx.y)*rows_per_warp;
    if (wrow0 >= nrows_x) {
        return;
    }
    const int row0 = wrow0 + (threadIdx.x / c_lanes)*c_rows;
    const void * vx = table[me];
    const int blocks_per_row_x = ncols_x / qk;
    uint64_t left = mask;
    while (left != 0) {
        const block_q8_1 * y[4];
        float * out[4];
        int n = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < c_group && left != 0) {
                const int r = __ffsll((long long) left) - 1;
                left &= left - 1;
                const int t = r / n_ids;
                const int k = r - t*n_ids;
                y[j]   = vy + (k % act_channels)*stride_channel_y + t*stride_col_y;
                out[j] = dst + k*stride_channel_dst + t*stride_col_dst;
                ++n;
            } else {
                y[j]   = vy;
                out[j] = dst;
            }
        }
        if (c_group >= 4 && n == 4) {
            moe_sw_rows<type, c_lanes, c_rows, c_group >= 4 ? 4 : 1>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x);
        } else if (c_group >= 3 && n == 3) {
            moe_sw_rows<type, c_lanes, c_rows, c_group >= 3 ? 3 : 1>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x);
        } else if (c_group >= 2 && n == 2) {
            moe_sw_rows<type, c_lanes, c_rows, c_group >= 2 ? 2 : 1>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x);
        } else {
            moe_sw_rows<type, c_lanes, c_rows, 1>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x);
        }
    }
    ggml_cuda_pdl_lc();
}

template <ggml_type type, int c_warps, int c_lanes, int c_rows, int c_group>
static void moe_sw_launch(const void * const * table, const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens, int64_t channels, int64_t ids_stride,
        const uint8_t * route_hot, int route_want_hot, cudaStream_t stream) {
    const int s11 = (int) (GGML_PAD(n_in, MATRIX_ROW_PADDING) / QK8_1);
    const int stride_row_x = (int) (ggml_row_size(type, n_in) / ggml_type_size(type));
    constexpr int rows_per_block = c_warps*(32/c_lanes)*c_rows;
    const ggml_cuda_kernel_launch_params params(dim3((n_out + rows_per_block - 1)/rows_per_block, n_ids*n_tokens),
            dim3(32, c_warps), 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_moe_sw<type, c_warps, c_lanes, c_rows, c_group>, params, table,
            (const block_q8_1 *) act_q8, ids, dst, (int) n_in, (int) n_out, stride_row_x, (int) channels,
            (int) channels*s11, s11, (int) (n_ids*n_out), (int) n_out, (int) n_ids, (int) n_tokens, (int) ids_stride,
            route_hot, route_want_hot, moe_bank_zero_cur());
}

// [MOEGAP HITG] Fused gate + up + SwiGLU form of the decode-once kernel (GGML_MOE_HIT_FUSED). Both
// projections and the SwiGLU of an expert are done in one pass, with our own arithmetic. Each warp computes the up
// and the gate rows of its expert for every member token from one read of the activation chunk; the up and gate sums are those of mul_mat_vec_q_moe (same lanes, same k
// order, same reduction), and the output is up * silu(gate), the bits of the separate GLU kernel (silu(gate) * up).
// One launch replaces the up and gate launches and the GLU launch of a pass.
// Route filter: a route works in a pass when (m0[e] && m1[e]) == want, so with the residency flags of both
// projections the hit pass takes the experts resident in both, and with the miss-pass skip flags (want 0) the miss
// pass takes every other expert the card computes. Every route of the layer is written once.
template <ggml_type type, int c_rows, int cols, bool c_smem>
static __device__ __forceinline__ void moe_hitg_rows(
        const void * vu, const void * vg, const block_q8_1 * const (&y)[4], float * const (&out)[4],
        const int row0, const int nrows_x, const int blocks_per_row_x, const int stride_row_x, const uint32_t * grid_s) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int kbx_offset = row0*stride_row_x;
    float tu[cols][c_rows];
    float tg[cols][c_rows];
#pragma unroll
    for (int c = 0; c < cols; ++c) {
#pragma unroll
        for (int i = 0; i < c_rows; ++i) {
            tu[c][i] = 0.0f;
            tg[c][i] = 0.0f;
        }
    }
    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));
#pragma unroll
        for (int i = 0; i < c_rows; ++i) {
            if (row0 + i < nrows_x) {
#pragma unroll
                for (int c = 0; c < cols; ++c) {
                    tu[c][i] += moe_d1_dot<type, c_rows, cols, c_smem>(grid_s, vu, &y[c][kby],
                            kbx_offset + i*stride_row_x + kbx, kqs);
                    tg[c][i] += moe_d1_dot<type, c_rows, cols, c_smem>(grid_s, vg, &y[c][kby],
                            kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < cols; ++c) {
#pragma unroll
        for (int i = 0; i < c_rows; ++i) {
            tu[c][i] = warp_reduce_sum<warp_size>(tu[c][i]);
            tg[c][i] = warp_reduce_sum<warp_size>(tg[c][i]);
        }
    }
#pragma unroll
    for (int i = 0; i < c_rows; ++i) {
        if (threadIdx.x == i && row0 + i < nrows_x) {
#pragma unroll
            for (int c = 0; c < cols; ++c) {
                out[c][row0 + i] = ggml_cuda_op_silu_single(tg[c][i]) * tu[c][i];
            }
        }
    }
}

// Grid and route handling as mul_mat_vec_q_moe_d1: (row tiles, routes in token-major order); the block of an
// expert's first route computes all of its routes, the others return.
template <ggml_type type, int c_warps, int c_rows, int c_group, bool c_smem>
__launch_bounds__(c_warps*32, 768/(c_warps*32))
static __global__ void mul_mat_vec_q_moe_hitg(
        const void * const * up_table, const void * const * gate_table, const block_q8_1 * vy, const int32_t * ids,
        float * dst, const int ncols_x, const int nrows_x, const int stride_row_x, const int act_channels,
        const int stride_col_y, const int stride_channel_y, const int stride_col_dst, const int stride_channel_dst,
        const int n_ids, const int n_tokens, const int ids_stride,
        const uint8_t * m0, const uint8_t * m1, const int want, const void * bank_zero) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int routes = n_ids*n_tokens;
    const int q = blockIdx.y;
    const int r0 = threadIdx.x;
    const int r1 = threadIdx.x + 32;
    ggml_cuda_pdl_sync();
    const int e0 = r0 < routes ? ids[(r0 / n_ids)*ids_stride + r0 % n_ids] : -1;
    const int e1 = r1 < routes ? ids[(r1 / n_ids)*ids_stride + r1 % n_ids] : -1;
    const int me = __shfl_sync(0xffffffff, q < 32 ? e0 : e1, q & 31);
    const uint64_t mask = (uint64_t) __ballot_sync(0xffffffff, e0 == me) |
                          ((uint64_t) __ballot_sync(0xffffffff, e1 == me) << 32);
    if ((mask & ((1ull << q) - 1)) != 0) {
        return;
    }
    if (((m0[me] != 0) && (m1[me] != 0)) != (want != 0)) {
        return;
    }
    if (bank_zero && up_table[me] == moe_bz(bank_zero) && gate_table[me] == moe_bz(bank_zero)) {
        if (moe_bz_write(bank_zero)) moe_bank_zero_routes<c_warps*c_rows>(mask, dst, nrows_x, n_ids, stride_col_dst, stride_channel_dst);
        return;
    }
    constexpr bool use_smem = c_smem && ggml_cuda_mmvq_smem_grid_type(type);
    constexpr int  smem_n   = type == GGML_TYPE_IQ3_XXS ? 256 : type == GGML_TYPE_IQ3_S ? 512 :
                              type == GGML_TYPE_IQ2_XXS ? 512 : type == GGML_TYPE_IQ2_XS ? 1024 : 2048;
    [[maybe_unused]] __shared__ uint32_t grid_s[use_smem ? smem_n : 1];
    if constexpr (use_smem) {
        const uint32_t * grid_g = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : type == GGML_TYPE_IQ3_S ? iq3s_grid :
                                  type == GGML_TYPE_IQ2_XXS ? (const uint32_t *) iq2xxs_grid :
                                  type == GGML_TYPE_IQ2_XS  ? (const uint32_t *) iq2xs_grid : (const uint32_t *) iq2s_grid;
        for (int i = threadIdx.y*32 + threadIdx.x; i < smem_n; i += c_warps*32) {
            grid_s[i] = grid_g[i];
        }
        __syncthreads();
    }
    const int row0 = (blockIdx.x*c_warps + threadIdx.y)*c_rows;
    if (row0 >= nrows_x) {
        return;
    }
    const void * vu = up_table[me];
    const void * vg = gate_table[me];
    const int blocks_per_row_x = ncols_x / qk;
    uint64_t left = mask;
    while (left != 0) {
        const block_q8_1 * y[4];
        float * out[4];
        int n = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < c_group && left != 0) {
                const int r = __ffsll((long long) left) - 1;
                left &= left - 1;
                const int t = r / n_ids;
                const int k = r - t*n_ids;
                y[j]   = vy + (k % act_channels)*stride_channel_y + t*stride_col_y;
                out[j] = dst + k*stride_channel_dst + t*stride_col_dst;
                ++n;
            } else {
                y[j]   = vy;
                out[j] = dst;
            }
        }
        if (c_group >= 2 && n == 2) {
            moe_hitg_rows<type, c_rows, c_group >= 2 ? 2 : 1, use_smem>(vu, vg, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, grid_s);
        } else {
            moe_hitg_rows<type, c_rows, 1, use_smem>(vu, vg, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, grid_s);
        }
    }
    ggml_cuda_pdl_lc();
}

// [MOEGAP HITGSW] Sub-warp rows for the fused gate/up/SwiGLU hit pass (GGML_MOE_HIT_FUSED_SHAPE=sw...). 16-lane gate/up rows keep 5 dots per
// lane busy at K = 2560. Each of the c_lanes lanes of a group stands in for 32/c_lanes lanes of the plain kernel
// ("virtual lanes", as moe_sw_rows), keeps their partial sums in the same k order and runs the same xor butterfly, so
// the up and gate sums, and up * silu(gate), have the bits of moe_hitg_rows / the plain kernels. c_kb > 0 is the
// row's block count known at compile time: the k loop then has a fixed trip count (predicated), so the loads of all
// its steps can be in flight together; the order of the additions does not change.
template <ggml_type type, int c_lanes, int c_rows, int cols, int c_kb, bool c_smem = false>
static __device__ __forceinline__ void moe_hitg_sw_rows(
        const void * vu, const void * vg, const block_q8_1 * const (&y)[4], float * const (&out)[4],
        const int row0, const int nrows_x, const int blocks_per_row_x, const int stride_row_x,
        const uint32_t * grid_s = nullptr) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr int VL = warp_size / c_lanes;
    static_assert(c_lanes >= 2 && c_lanes <= 16 && warp_size % c_lanes == 0 && c_rows <= c_lanes, "bad sub-warp shape");
    const int p = threadIdx.x % c_lanes;
    const int kbx_offset = row0*stride_row_x;
    const int kb = c_kb > 0 ? c_kb : blocks_per_row_x;
    float tu[VL][cols][c_rows];
    float tg[VL][cols][c_rows];
#pragma unroll
    for (int j = 0; j < VL; ++j) {
#pragma unroll
        for (int c = 0; c < cols; ++c) {
#pragma unroll
            for (int i = 0; i < c_rows; ++i) {
                tu[j][c][i] = 0.0f;
                tg[j][c][i] = 0.0f;
            }
        }
    }
    constexpr int n_it = c_kb > 0 ? (c_kb + blocks_per_iter - 1) / blocks_per_iter : 1;
#pragma unroll
    for (int j = 0; j < VL; ++j) {
        const int v = p + c_lanes*j;   // the plain kernel's lane this register set stands for
        const int kqs = vdr * (v % (qi/vdr));
        if constexpr (c_kb > 0) {
#pragma unroll
            for (int it = 0; it < n_it; ++it) {
                const int kbx = v / (qi/vdr) + it*blocks_per_iter;
                if (kbx < kb) {
                    const int kby = kbx * (qk/QK8_1);
#pragma unroll
                    for (int i = 0; i < c_rows; ++i) {
                        if (row0 + i < nrows_x) {
#pragma unroll
                            for (int c = 0; c < cols; ++c) {
                                tu[j][c][i] += moe_d1_dot<type, c_rows, cols, c_smem>(grid_s, vu, &y[c][kby],
                                        kbx_offset + i*stride_row_x + kbx, kqs);
                                tg[j][c][i] += moe_d1_dot<type, c_rows, cols, c_smem>(grid_s, vg, &y[c][kby],
                                        kbx_offset + i*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
        } else {
            for (int kbx = v / (qi/vdr); kbx < kb; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
#pragma unroll
                for (int i = 0; i < c_rows; ++i) {
                    if (row0 + i < nrows_x) {
#pragma unroll
                        for (int c = 0; c < cols; ++c) {
                            tu[j][c][i] += moe_d1_dot<type, c_rows, cols, c_smem>(grid_s, vu, &y[c][kby],
                                    kbx_offset + i*stride_row_x + kbx, kqs);
                            tg[j][c][i] += moe_d1_dot<type, c_rows, cols, c_smem>(grid_s, vg, &y[c][kby],
                                    kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }
    // butterfly steps 16 .. c_lanes: partner lane v ^ o is virtual set j ^ (o / c_lanes) of this lane
#pragma unroll
    for (int o = warp_size/2; o >= c_lanes; o >>= 1) {
        float nu[VL][cols][c_rows];
        float ng[VL][cols][c_rows];
#pragma unroll
        for (int j = 0; j < VL; ++j) {
#pragma unroll
            for (int c = 0; c < cols; ++c) {
#pragma unroll
                for (int i = 0; i < c_rows; ++i) {
                    nu[j][c][i] = tu[j][c][i] + tu[j ^ (o / c_lanes)][c][i];
                    ng[j][c][i] = tg[j][c][i] + tg[j ^ (o / c_lanes)][c][i];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < VL; ++j) {
#pragma unroll
            for (int c = 0; c < cols; ++c) {
#pragma unroll
                for (int i = 0; i < c_rows; ++i) {
                    tu[j][c][i] = nu[j][c][i];
                    tg[j][c][i] = ng[j][c][i];
                }
            }
        }
    }
    // steps below c_lanes stay inside the aligned group
#pragma unroll
    for (int o = c_lanes/2; o > 0; o >>= 1) {
#pragma unroll
        for (int c = 0; c < cols; ++c) {
#pragma unroll
            for (int i = 0; i < c_rows; ++i) {
                tu[0][c][i] += __shfl_xor_sync(0xffffffff, tu[0][c][i], o, warp_size);
                tg[0][c][i] += __shfl_xor_sync(0xffffffff, tg[0][c][i], o, warp_size);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < c_rows; ++i) {
        if (p == i && row0 + i < nrows_x) {
#pragma unroll
            for (int c = 0; c < cols; ++c) {
                out[c][row0 + i] = ggml_cuda_op_silu_single(tg[0][c][i]) * tu[0][c][i];
            }
        }
    }
}

// Grid and route handling as mul_mat_vec_q_moe_hitg; a warp covers (32/c_lanes)*c_rows rows, members are taken
// c_group (up to 4) tokens at a time for one read of the expert's rows.
template <ggml_type type, int c_warps, int c_lanes, int c_rows, int c_group, int c_kb, bool c_smem = false>
__launch_bounds__(c_warps*32, 768/(c_warps*32))
static __global__ void mul_mat_vec_q_moe_hitg_sw(
        const void * const * up_table, const void * const * gate_table, const block_q8_1 * vy, const int32_t * ids,
        float * dst, const int ncols_x, const int nrows_x, const int stride_row_x, const int act_channels,
        const int stride_col_y, const int stride_channel_y, const int stride_col_dst, const int stride_channel_dst,
        const int n_ids, const int n_tokens, const int ids_stride,
        const uint8_t * m0, const uint8_t * m1, const int want, const void * bank_zero) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int rows_per_warp = (32/c_lanes)*c_rows;
    const int routes = n_ids*n_tokens;
    const int q = blockIdx.y;
    const int r0 = threadIdx.x;
    const int r1 = threadIdx.x + 32;
    ggml_cuda_pdl_sync();
    const int e0 = r0 < routes ? ids[(r0 / n_ids)*ids_stride + r0 % n_ids] : -1;
    const int e1 = r1 < routes ? ids[(r1 / n_ids)*ids_stride + r1 % n_ids] : -1;
    const int me = __shfl_sync(0xffffffff, q < 32 ? e0 : e1, q & 31);
    const uint64_t mask = (uint64_t) __ballot_sync(0xffffffff, e0 == me) |
                          ((uint64_t) __ballot_sync(0xffffffff, e1 == me) << 32);
    if ((mask & ((1ull << q) - 1)) != 0) {
        return;
    }
    if (((m0[me] != 0) && (m1[me] != 0)) != (want != 0)) {
        return;
    }
    if (bank_zero && up_table[me] == moe_bz(bank_zero) && gate_table[me] == moe_bz(bank_zero)) {
        if (moe_bz_write(bank_zero)) moe_bank_zero_routes<c_warps*rows_per_warp>(mask, dst, nrows_x, n_ids, stride_col_dst, stride_channel_dst);
        return;
    }
    // [MOEGAP HITGSW s] codebook copy in shared memory, as mul_mat_vec_q_moe_hitg (block-uniform point: every
    // return above depends only on blockIdx.y)
    constexpr bool use_smem = c_smem && ggml_cuda_mmvq_smem_grid_type(type);
    constexpr int  smem_n   = type == GGML_TYPE_IQ3_XXS ? 256 : type == GGML_TYPE_IQ3_S ? 512 :
                              type == GGML_TYPE_IQ2_XXS ? 512 : type == GGML_TYPE_IQ2_XS ? 1024 : 2048;
    [[maybe_unused]] __shared__ uint32_t grid_s[use_smem ? smem_n : 1];
    if constexpr (use_smem) {
        const uint32_t * grid_g = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : type == GGML_TYPE_IQ3_S ? iq3s_grid :
                                  type == GGML_TYPE_IQ2_XXS ? (const uint32_t *) iq2xxs_grid :
                                  type == GGML_TYPE_IQ2_XS  ? (const uint32_t *) iq2xs_grid : (const uint32_t *) iq2s_grid;
        for (int i = threadIdx.y*32 + threadIdx.x; i < smem_n; i += c_warps*32) {
            grid_s[i] = grid_g[i];
        }
        __syncthreads();
    }
    const int wrow0 = (blockIdx.x*c_warps + threadIdx.y)*rows_per_warp;
    if (wrow0 >= nrows_x) {
        return;
    }
    const int row0 = wrow0 + (threadIdx.x / c_lanes)*c_rows;
    const void * vu = up_table[me];
    const void * vg = gate_table[me];
    const int blocks_per_row_x = ncols_x / qk;
    uint64_t left = mask;
    while (left != 0) {
        const block_q8_1 * y[4];
        float * out[4];
        int n = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < c_group && left != 0) {
                const int r = __ffsll((long long) left) - 1;
                left &= left - 1;
                const int t = r / n_ids;
                const int k = r - t*n_ids;
                y[j]   = vy + (k % act_channels)*stride_channel_y + t*stride_col_y;
                out[j] = dst + k*stride_channel_dst + t*stride_col_dst;
                ++n;
            } else {
                y[j]   = vy;
                out[j] = dst;
            }
        }
        if (c_group >= 4 && n == 4) {
            moe_hitg_sw_rows<type, c_lanes, c_rows, c_group >= 4 ? 4 : 1, c_kb, use_smem>(vu, vg, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, grid_s);
        } else if (c_group >= 3 && n == 3) {
            moe_hitg_sw_rows<type, c_lanes, c_rows, c_group >= 3 ? 3 : 1, c_kb, use_smem>(vu, vg, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, grid_s);
        } else if (c_group >= 2 && n == 2) {
            moe_hitg_sw_rows<type, c_lanes, c_rows, c_group >= 2 ? 2 : 1, c_kb, use_smem>(vu, vg, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, grid_s);
        } else {
            moe_hitg_sw_rows<type, c_lanes, c_rows, 1, c_kb, use_smem>(vu, vg, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, grid_s);
        }
    }
    ggml_cuda_pdl_lc();
}

template <ggml_type type, int c_warps, int c_lanes, int c_rows, int c_group, bool c_smem = false>
static void moe_hitg_sw_launch(const void * const * up_table, const void * const * gate_table, const char * act_q8,
        const int32_t * ids, float * dst, int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens, int64_t channels,
        int64_t ids_stride, const uint8_t * m0, const uint8_t * m1, int want, cudaStream_t stream) {
    const int s11 = (int) (GGML_PAD(n_in, MATRIX_ROW_PADDING) / QK8_1);
    const int stride_row_x = (int) (ggml_row_size(type, n_in) / ggml_type_size(type));
    constexpr int rows_per_block = c_warps*(32/c_lanes)*c_rows;
    const ggml_cuda_kernel_launch_params params(dim3((n_out + rows_per_block - 1)/rows_per_block, n_ids*n_tokens),
            dim3(32, c_warps), 0, stream);
#define MOE_HITG_SW_KARGS up_table, gate_table, (const block_q8_1 *) act_q8, ids, dst, (int) n_in, (int) n_out, \
        stride_row_x, (int) channels, (int) channels*s11, s11, (int) (n_ids*n_out), (int) n_out, (int) n_ids, \
        (int) n_tokens, (int) ids_stride, m0, m1, want, moe_bank_zero_cur()
    if (n_in == 10*ggml_cuda_type_traits<type>::qk) {   // Flash-Next gate/up: K = 2560, 10 blocks per row
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_hitg_sw<type, c_warps, c_lanes, c_rows, c_group, 10, c_smem>, params, MOE_HITG_SW_KARGS);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_hitg_sw<type, c_warps, c_lanes, c_rows, c_group, 0, c_smem>, params, MOE_HITG_SW_KARGS);
    }
#undef MOE_HITG_SW_KARGS
}

template <ggml_type type, int c_warps, int c_rows, int c_group, bool c_smem = false>
static void moe_hitg_launch(const void * const * up_table, const void * const * gate_table, const char * act_q8,
        const int32_t * ids, float * dst, int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens, int64_t channels,
        int64_t ids_stride, const uint8_t * m0, const uint8_t * m1, int want, cudaStream_t stream) {
    const int s11 = (int) (GGML_PAD(n_in, MATRIX_ROW_PADDING) / QK8_1);
    const int stride_row_x = (int) (ggml_row_size(type, n_in) / ggml_type_size(type));
    constexpr int rows_per_block = c_warps*c_rows;
    const ggml_cuda_kernel_launch_params params(dim3((n_out + rows_per_block - 1)/rows_per_block, n_ids*n_tokens),
            dim3(32, c_warps), 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_moe_hitg<type, c_warps, c_rows, c_group, c_smem>, params, up_table, gate_table,
            (const block_q8_1 *) act_q8, ids, dst, (int) n_in, (int) n_out, stride_row_x, (int) channels,
            (int) channels*s11, s11, (int) (n_ids*n_out), (int) n_out, (int) n_ids, (int) n_tokens, (int) ids_stride,
            m0, m1, want, moe_bank_zero_cur());
}

// check mode: dst must equal silu(gate) * up of the plain kernel on every route of the pass
static __global__ void moe_hitg_check_kernel(const float * up, const float * gate, const float * dst,
        const int32_t * ids, const uint8_t * m0, const uint8_t * m1, int want, int n_out, int n_ids, int n_tokens,
        int ids_stride) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_out*n_ids*n_tokens) {
        return;
    }
    const int route = i / n_out;
    const int t = route / n_ids, k = route % n_ids;
    const int e = ids[t*ids_stride + k];
    if (((m0[e] != 0) && (m1[e] != 0)) != (want != 0)) {
        return;
    }
    const float ref = ggml_cuda_op_silu_single(gate[i]) * up[i];
    if (__float_as_uint(ref) != __float_as_uint(dst[i])) {
        printf("[moe-hitg] check FAILED: route %d (token %d rank %d expert %d) row %d: %.9g vs %.9g\n",
                route, t, k, e, i % n_out, ref, dst[i]);
        __trap();
    }
}
#endif

template <ggml_type type>
static void ggml_cuda_moe_cache_mmv_t(
        const void * pool, const char * act_q8,
        const int32_t * ids_dev, const int32_t * act_ids_dev,
        float * dst_dev, int64_t n_in, int64_t n_out, int64_t n_slots,
        int64_t slot_stride_bytes, int64_t n_hits, int64_t act_rows,
        cudaStream_t stream) {
    const int64_t ts0 = ggml_type_size(type);
    const int64_t ne10_padded = GGML_PAD(n_in, MATRIX_ROW_PADDING);
    const int64_t s01 = ggml_row_size(type, n_in) / ts0;
    const int64_t s02 = slot_stride_bytes / ts0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s12 = act_rows * s11;

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_moe_launch<type>(
        pool, act_q8, ids_dev, act_ids_dev, nullptr, fusion_local, dst_dev, n_in,
        init_fastdiv_values(act_rows), n_out,
        s01, s12, n_out, s02, s11, n_out,
        1, n_hits, warp_size, n_hits,
        0.0f, 0.0f, 0.0f, 0.0f, stream);

    GGML_UNUSED(n_slots);
}

void ggml_cuda_moe_cache_mmv(
    const void * pool, ggml_type type0, const char * act_q8,
    const int32_t * ids_dev, const int32_t * act_ids_dev,
    float * dst_dev, int64_t n_in, int64_t n_out, int64_t n_slots,
    int64_t slot_stride_bytes, int64_t n_hits, int64_t act_rows, cudaStream_t stream) {

    const int64_t ts0 = ggml_type_size(type0);
    GGML_ASSERT(slot_stride_bytes % ts0 == 0);

    if (!act_ids_dev) {
        const int64_t ne10_padded = GGML_PAD(n_in, MATRIX_ROW_PADDING);
        const int64_t s01 = ggml_row_size(type0, n_in) / ts0;
        const int64_t s02 = slot_stride_bytes / ts0;
        const int64_t s11 = ne10_padded / QK8_1;
        const int64_t s12 = act_rows * s11;
        ggml_cuda_mm_fusion_args_device fusion_local{};
        mmvq_detail::switch_type(
            pool, type0, act_q8, ids_dev, fusion_local, dst_dev, n_in,
            n_out, 1, s01, s12, n_out,
            n_slots, act_rows, n_hits, s02, s11, n_out,
            1, 1, s02*n_slots, s12, n_out*n_hits, n_hits, stream,
            false);
        return;
    }

#define MOE_CACHE_MMV_CASE(type_name) \
        case type_name: \
            ggml_cuda_moe_cache_mmv_t<type_name>( \
                pool, act_q8, ids_dev, act_ids_dev, dst_dev, n_in, n_out, \
                n_slots, slot_stride_bytes, n_hits, act_rows, stream); \
            break
    switch (type0) {
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q1_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q2_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q4_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q4_1);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q5_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q5_1);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q8_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_MXFP4);
        MOE_CACHE_MMV_CASE(GGML_TYPE_NVFP4);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q2_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q3_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q4_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q5_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q6_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ2_XXS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ2_XS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ2_S);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ3_XXS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ3_S);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ1_S);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ1_M);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ4_NL);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ4_XS);
        default:
            GGML_ABORT("unsupported MoE cache type");
    }
#undef MOE_CACHE_MMV_CASE
}

template <ggml_type type>
static void ggml_cuda_moe_table_mmv_t(const void * const * table, const char * act_q8,
        const int32_t * ids, float * dst, int64_t n_in, int64_t n_out,
        int64_t n_ids, int64_t n_tokens, int64_t act_channels, int64_t ids_stride, cudaStream_t stream) {
    ggml_cuda_mm_fusion_args_device fusion{};
    const int64_t s11 = GGML_PAD(n_in, MATRIX_ROW_PADDING) / QK8_1;
    mul_mat_vec_q_moe_launch<type>(
        nullptr, act_q8, ids, nullptr, nullptr, fusion, dst, n_in,
        init_fastdiv_values(act_channels), n_out,
        ggml_row_size(type, n_in) / ggml_type_size(type), act_channels*s11, n_ids*n_out,
        0, s11, n_out, n_tokens, ids_stride,
        ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size, n_ids,
        0.0f, 0.0f, 0.0f, 0.0f, stream, table);
}

// fork (missjoin hit-first): the same launch restricted to routes whose expert residency flag matches.
template <ggml_type type>
static void ggml_cuda_moe_table_mmv_filtered_t(const void * const * table, const char * act_q8,
        const int32_t * ids, float * dst, int64_t n_in, int64_t n_out,
        int64_t n_ids, int64_t n_tokens, int64_t act_channels, int64_t ids_stride,
        const uint8_t * route_hot, int route_want_hot, cudaStream_t stream) {
    ggml_cuda_mm_fusion_args_device fusion{};
    const int64_t s11 = GGML_PAD(n_in, MATRIX_ROW_PADDING) / QK8_1;
    mul_mat_vec_q_moe_launch<type, false, false, true>(
        nullptr, act_q8, ids, nullptr, nullptr, fusion, dst, n_in,
        init_fastdiv_values(act_channels), n_out,
        ggml_row_size(type, n_in) / ggml_type_size(type), act_channels*s11, n_ids*n_out,
        0, s11, n_out, n_tokens, ids_stride,
        ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size, n_ids,
        0.0f, 0.0f, 0.0f, 0.0f, stream, table, nullptr, route_hot, route_want_hot);
}

// Types with a filtered instantiation (the measured model inventory plus the test fixture type).
bool ggml_cuda_moe_table_mmv_filtered_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0: case GGML_TYPE_Q4_0: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q4_K:
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_moe_table_mmv_filtered(const void * const * table, ggml_type type,
        const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens,
        int64_t act_channels, int64_t ids_stride, const uint8_t * route_hot, int route_want_hot, cudaStream_t stream) {
#define MOE_TABLE_FILTERED_CASE(T) case T: ggml_cuda_moe_table_mmv_filtered_t<T>(table, act_q8, ids, dst, n_in, n_out, n_ids, n_tokens, act_channels, ids_stride, route_hot, route_want_hot, stream); return true
    switch (type) {
        MOE_TABLE_FILTERED_CASE(GGML_TYPE_Q2_0);
        MOE_TABLE_FILTERED_CASE(GGML_TYPE_Q4_0);
        MOE_TABLE_FILTERED_CASE(GGML_TYPE_IQ2_XXS);
        MOE_TABLE_FILTERED_CASE(GGML_TYPE_IQ2_XS);
        MOE_TABLE_FILTERED_CASE(GGML_TYPE_IQ2_S);
        MOE_TABLE_FILTERED_CASE(GGML_TYPE_IQ3_XXS);
        MOE_TABLE_FILTERED_CASE(GGML_TYPE_IQ3_S);
        MOE_TABLE_FILTERED_CASE(GGML_TYPE_IQ4_NL);
        MOE_TABLE_FILTERED_CASE(GGML_TYPE_IQ4_XS);
        MOE_TABLE_FILTERED_CASE(GGML_TYPE_Q4_K);
        default: return false;
    }
#undef MOE_TABLE_FILTERED_CASE
}

void ggml_cuda_moe_table_mmv(const void * const * table, ggml_type type,
        const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens,
        int64_t act_channels, int64_t ids_stride, cudaStream_t stream) {
#define MOE_TABLE_CASE(T) case T: ggml_cuda_moe_table_mmv_t<T>(table, act_q8, ids, dst, n_in, n_out, n_ids, n_tokens, act_channels, ids_stride, stream); break
    switch (type) {
        MOE_TABLE_CASE(GGML_TYPE_Q1_0);
        MOE_TABLE_CASE(GGML_TYPE_Q2_0);
        MOE_TABLE_CASE(GGML_TYPE_Q4_0);
        MOE_TABLE_CASE(GGML_TYPE_Q4_1);
        MOE_TABLE_CASE(GGML_TYPE_Q5_0);
        MOE_TABLE_CASE(GGML_TYPE_Q5_1);
        MOE_TABLE_CASE(GGML_TYPE_Q8_0);
        MOE_TABLE_CASE(GGML_TYPE_MXFP4);
        MOE_TABLE_CASE(GGML_TYPE_NVFP4);
        MOE_TABLE_CASE(GGML_TYPE_Q2_K);
        MOE_TABLE_CASE(GGML_TYPE_Q3_K);
        MOE_TABLE_CASE(GGML_TYPE_Q4_K);
        MOE_TABLE_CASE(GGML_TYPE_Q5_K);
        MOE_TABLE_CASE(GGML_TYPE_Q6_K);
        MOE_TABLE_CASE(GGML_TYPE_IQ2_XXS);
        MOE_TABLE_CASE(GGML_TYPE_IQ2_XS);
        MOE_TABLE_CASE(GGML_TYPE_IQ2_S);
        MOE_TABLE_CASE(GGML_TYPE_IQ3_XXS);
        MOE_TABLE_CASE(GGML_TYPE_IQ3_S);
        MOE_TABLE_CASE(GGML_TYPE_IQ1_S);
        MOE_TABLE_CASE(GGML_TYPE_IQ1_M);
        MOE_TABLE_CASE(GGML_TYPE_IQ4_NL);
        MOE_TABLE_CASE(GGML_TYPE_IQ4_XS);
        default: GGML_ABORT("unsupported mapped expert type");
    }
#undef MOE_TABLE_CASE
}

// fork: gate and up keep independent resident/mapped expert address tables.
template <ggml_type type>
static void ggml_cuda_moe_table_mmv_fused_t(const void * const * up_table, const void * const * gate_table,
        const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens,
        int64_t act_channels, int64_t ids_stride, cudaStream_t stream) {
    ggml_cuda_mm_fusion_args_device fusion{};
    fusion.gate = gate_table;
    fusion.glu_op = GGML_GLU_OP_SWIGLU;
    const int64_t s11 = GGML_PAD(n_in, MATRIX_ROW_PADDING) / QK8_1;
    mul_mat_vec_q_moe_launch<type, true>(nullptr, act_q8, ids, nullptr, nullptr, fusion, dst,
            n_in, init_fastdiv_values(act_channels), n_out,
            ggml_row_size(type, n_in) / ggml_type_size(type), act_channels*s11, n_ids*n_out,
            0, s11, n_out, n_tokens, ids_stride,
            ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size, n_ids,
            0.0f, 0.0f, 0.0f, 0.0f, stream, up_table, gate_table);
}

void ggml_cuda_moe_table_mmv_fused(const void * const * up_table, const void * const * gate_table, ggml_type type,
        const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens,
        int64_t act_channels, int64_t ids_stride, cudaStream_t stream) {
#define MOE_TABLE_FUSED_CASE(T) case T: ggml_cuda_moe_table_mmv_fused_t<T>(up_table, gate_table, act_q8, ids, dst, n_in, n_out, n_ids, n_tokens, act_channels, ids_stride, stream); break
    switch (type) {
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q1_0);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q2_0);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q4_0);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q4_1);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q5_0);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q5_1);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q8_0);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_MXFP4);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_NVFP4);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q2_K);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q3_K);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q4_K);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q5_K);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_Q6_K);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_IQ2_XXS);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_IQ2_XS);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_IQ2_S);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_IQ3_XXS);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_IQ3_S);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_IQ1_S);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_IQ1_M);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_IQ4_NL);
        MOE_TABLE_FUSED_CASE(GGML_TYPE_IQ4_XS);
        default: GGML_ABORT("unsupported fused mapped expert type");
    }
#undef MOE_TABLE_FUSED_CASE
}

// fork: off by default; check mode compares the actual independent-route kernel on the same stream.
bool ggml_cuda_moe_table_mmv_grouped_try(ggml_backend_cuda_context & ctx,
        const void * const * table, const void * const * gate_table, ggml_type type,
        const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens, int64_t channels, int64_t ids_stride) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const char * env = getenv("GGML_MOE_MMV_GROUPED");
    const bool check = env && (strcmp(env, "check") == 0 || strcmp(env, "2") == 0);
    // [VBEAT 1b] a type list limits grouping to those types: "iq3_s,q2_0", or "fused:iq3_s" for the fused
    // gate/up call only (the measured win: IQ3_S fused 104.3 vs 129.4 us at width 5; unfused grouped is slower).
    bool listed = false;
    if (env && !check && strcmp(env, "1") != 0) {
        const bool fused_only = strncmp(env, "fused:", 6) == 0;
        const std::string names = std::string(",") + (fused_only ? env + 6 : env) + ",";
        listed = (!fused_only || gate_table) &&
                 names.find(std::string(",") + ggml_type_name(type) + ",") != std::string::npos;
    }
    if (!env || (!check && !listed && strcmp(env, "1") != 0) || ggml_cuda_info().devices[ctx.device].cc != 860 ||
            (type != GGML_TYPE_IQ3_S && type != GGML_TYPE_IQ4_NL && type != GGML_TYPE_Q2_0) ||
            n_tokens < 2 || n_tokens > 5 || n_ids < 1 || n_ids > 64 || channels < 1 || channels > n_ids ||
            n_in < 1 || n_in > INT_MAX - MATRIX_ROW_PADDING || n_in % ggml_blck_size(type) != 0 ||
            n_out < 1 || n_out > INT_MAX / (n_ids*n_tokens) || n_out > INT_MAX / (n_in / ggml_blck_size(type)) ||
            ids_stride < n_ids || ids_stride > INT_MAX / n_tokens) {
        return false;
    }
    ggml_cuda_pool_alloc<float> reference(ctx.pool());
    if (check) {
        float * ref = reference.alloc((size_t)(n_out*n_ids*n_tokens));
        if (gate_table) {
            ggml_cuda_moe_table_mmv_fused(table, gate_table, type, act_q8, ids, ref,
                    n_in, n_out, n_ids, n_tokens, channels, ids_stride, ctx.stream());
        } else {
            ggml_cuda_moe_table_mmv(table, type, act_q8, ids, ref,
                    n_in, n_out, n_ids, n_tokens, channels, ids_stride, ctx.stream());
        }
        GGML_LOG_INFO("[moe-cache] grouped MMV check: type=%s tokens=%lld channels=%lld fused=%d\n",
                ggml_type_name(type), (long long)n_tokens, (long long)channels, gate_table != nullptr);
    }
    const ggml_cuda_kernel_launch_params params(dim3((n_out + 7)/8, n_ids*n_tokens), dim3(32, 4), 0, ctx.stream());
#define MOE_GROUPED_CASE(T) \
    case T: \
        if (gate_table) { \
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped<T, true>, params, table, gate_table, \
                    (const block_q8_1 *)act_q8, ids, dst, (int)n_in, (int)n_out, (int)n_ids, (int)n_tokens, (int)channels, (int)ids_stride); \
        } else { \
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped<T, false>, params, table, gate_table, \
                    (const block_q8_1 *)act_q8, ids, dst, (int)n_in, (int)n_out, (int)n_ids, (int)n_tokens, (int)channels, (int)ids_stride); \
        } \
        break
    switch (type) {
        MOE_GROUPED_CASE(GGML_TYPE_IQ3_S);
        MOE_GROUPED_CASE(GGML_TYPE_IQ4_NL);
        MOE_GROUPED_CASE(GGML_TYPE_Q2_0);
        default: GGML_ABORT("unsupported grouped MoE type");
    }
#undef MOE_GROUPED_CASE
    if (check) {
        const int count = n_out*n_ids*n_tokens;
        moe_grouped_check<<<(count + 255LL)/256, 256, 0, ctx.stream()>>>(
                (const uint32_t *)reference.get(), (const uint32_t *)dst, count);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, table, gate_table, type, act_q8, ids, dst, n_in, n_out, n_ids, n_tokens, channels, ids_stride);
    return false;
#endif
}

// [VBEAT D1] decode-once expert kernel; see mul_mat_vec_q_moe_d1. GGML_MOE_MMV_D1: 0 off, 1 on, check = run the
// plain kernel too and trap on any bit difference. GGML_MOE_MMV_D1_SHAPE: warps x rows per warp (4x2, 8x2, 8x1, 4x4),
// with a gN suffix for at most N routes per weight pass (4x2g2, 8x2g2, 8x1g2, 4x2g1; no suffix = 4) and an s suffix
// for the shared-memory IQ2/IQ3 codebook (4x2s, 4x2g2s, 8x2g2s; other types ignore it). Built for the Flash-Next
// expert types only (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S gate-up, IQ4_NL/Q2_0 down); other types keep the plain kernel.
// GGML_MOE_MMV_D1_MIN_TOKENS: narrowest batch that uses it (default 1).
static int moe_d1_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_MOE_MMV_D1");
        if (!e) {
            return 0;
        }
        return strcmp(e, "check") == 0 ? 2 : atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

// [MOEGAP DOWNSW] GGML_MOE_DOWN_SW: 0 off, 1 on, check (trap on any bit difference to the plain kernel); the
// Q2_0 / IQ4_NL expert projections (Flash-Next's down) then take mul_mat_vec_q_moe_sw, whatever GGML_MOE_MMV_D1 says.
// GGML_MOE_DOWN_SW_SHAPE: lanes per row x rows per lane group, gN = routes per weight pass, wN = warps per block:
// 8x2 (default: 8x2g2w4), 16x2, 8x1, 8x2g1, 8x2w8, 16x1, 8x2g4, 4x2.
static int moe_sw_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_MOE_DOWN_SW");
        if (!e) {
            return 0;
        }
        return strcmp(e, "check") == 0 ? 2 : atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

static std::atomic<unsigned long long> g_moe_sw_count{0};
unsigned long long ggml_cuda_moe_down_sw_count() { return g_moe_sw_count.load(std::memory_order_relaxed); }

bool ggml_cuda_moe_down_sw_on(ggml_type type) {
    return moe_sw_mode() != 0 && (type == GGML_TYPE_Q2_0 || type == GGML_TYPE_IQ4_NL);
}

bool ggml_cuda_moe_table_mmv_d1_try(ggml_backend_cuda_context & ctx,
        const void * const * table, ggml_type type, const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens, int64_t channels, int64_t ids_stride,
        const uint8_t * route_hot, int route_want_hot) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool sw = ggml_cuda_moe_down_sw_on(type);
    const int mode = sw ? moe_sw_mode() : moe_d1_mode();
    static const int shape = [] {
        const char * e = getenv("GGML_MOE_MMV_D1_SHAPE");
        static const char * const names[] = { "4x2", "8x2", "4x2g2", "8x2g2", "8x1g2", "4x2g1", "4x2s", "4x2g2s", "8x2g2s" };
        for (int i = 0; e && i < 9; ++i) {
            if (strcmp(e, names[i]) == 0) {
                return i;
            }
        }
        return 0;
    }();
    static const int min_tokens = [] {
        const char * e = getenv("GGML_MOE_MMV_D1_MIN_TOKENS");
        return e ? std::max(1, atoi(e)) : 1;
    }();
    const bool d1_type = type == GGML_TYPE_Q2_0 || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
                         type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL;
    if (mode == 0 || !d1_type || ggml_cuda_info().devices[ctx.device].cc != 860 || !ggml_cuda_moe_table_mmv_filtered_supported(type) ||
            n_tokens < min_tokens || n_tokens > 8 || n_ids < 1 || n_ids*n_tokens > 64 || channels < 1 || channels > n_ids ||
            n_in < 1 || n_in > INT_MAX / 2 || n_in % ggml_blck_size(type) != 0 ||
            n_out < 1 || n_out > INT_MAX / (n_ids*n_tokens) || ids_stride < n_ids || ids_stride > INT_MAX / n_tokens) {
        return false;
    }
    if (sw) { g_moe_sw_count.fetch_add(1, std::memory_order_relaxed); }
    static const int sw_shape = [] {
        const char * e = getenv("GGML_MOE_DOWN_SW_SHAPE");
        static const char * const names[] = { "8x2", "16x2", "8x1", "8x2g1", "8x2w8", "16x1", "8x2g4", "4x2" };
        for (int i = 0; e && i < 8; ++i) {
            if (strcmp(e, names[i]) == 0) {
                return i;
            }
        }
        return 0;
    }();
    const int64_t count = n_out*n_ids*n_tokens;
    ggml_cuda_pool_alloc<float> reference(ctx.pool());
    cudaStream_t stream = ctx.stream();
    if (mode == 2) {
        float * ref = reference.alloc((size_t) count);
        if (route_hot) {
            // a filtered pass writes only its routes: start the reference from the same buffer contents
            CUDA_CHECK(cudaMemcpyAsync(ref, dst, (size_t) count*sizeof(float), cudaMemcpyDeviceToDevice, stream));
            GGML_ASSERT(ggml_cuda_moe_table_mmv_filtered(table, type, act_q8, ids, ref, n_in, n_out, n_ids, n_tokens,
                    channels, ids_stride, route_hot, route_want_hot, stream));
        } else {
            ggml_cuda_moe_table_mmv(table, type, act_q8, ids, ref, n_in, n_out, n_ids, n_tokens, channels, ids_stride, stream);
        }
    }
#define MOE_D1_ARGS table, act_q8, ids, dst, n_in, n_out, n_ids, n_tokens, channels, ids_stride, route_hot, route_want_hot, stream
#define MOE_D1_SHAPES(T) \
    case T: \
        switch (shape) { \
            case 1:  moe_d1_launch<T, 8, 2, 4>(MOE_D1_ARGS); break; \
            case 2:  moe_d1_launch<T, 4, 2, 2>(MOE_D1_ARGS); break; \
            case 3:  moe_d1_launch<T, 8, 2, 2>(MOE_D1_ARGS); break; \
            case 4:  moe_d1_launch<T, 8, 1, 2>(MOE_D1_ARGS); break; \
            case 5:  moe_d1_launch<T, 4, 2, 1>(MOE_D1_ARGS); break; \
            case 6:  moe_d1_launch<T, 4, 2, 4, ggml_cuda_mmvq_smem_grid_type(T)>(MOE_D1_ARGS); break; \
            case 7:  moe_d1_launch<T, 4, 2, 2, ggml_cuda_mmvq_smem_grid_type(T)>(MOE_D1_ARGS); break; \
            case 8:  moe_d1_launch<T, 8, 2, 2, ggml_cuda_mmvq_smem_grid_type(T)>(MOE_D1_ARGS); break; \
            default: moe_d1_launch<T, 4, 2, 4>(MOE_D1_ARGS); break; \
        } \
        break
#define MOE_SW_SHAPES(T) \
    case T: \
        switch (sw_shape) { \
            case 1:  moe_sw_launch<T, 4, 16, 2, 2>(MOE_D1_ARGS); break; \
            case 2:  moe_sw_launch<T, 4,  8, 1, 2>(MOE_D1_ARGS); break; \
            case 3:  moe_sw_launch<T, 4,  8, 2, 1>(MOE_D1_ARGS); break; \
            case 4:  moe_sw_launch<T, 8,  8, 2, 2>(MOE_D1_ARGS); break; \
            case 5:  moe_sw_launch<T, 4, 16, 1, 2>(MOE_D1_ARGS); break; \
            case 6:  moe_sw_launch<T, 4,  8, 2, 4>(MOE_D1_ARGS); break; \
            case 7:  moe_sw_launch<T, 4,  4, 2, 2>(MOE_D1_ARGS); break; \
            default: moe_sw_launch<T, 4,  8, 2, 2>(MOE_D1_ARGS); break; \
        } \
        break
    if (sw) {
        switch (type) {
            MOE_SW_SHAPES(GGML_TYPE_Q2_0);
            MOE_SW_SHAPES(GGML_TYPE_IQ4_NL);
            default: GGML_ABORT("unsupported sub-warp MoE type");
        }
    } else switch (type) {
        MOE_D1_SHAPES(GGML_TYPE_Q2_0);
        MOE_D1_SHAPES(GGML_TYPE_IQ2_XXS);
        MOE_D1_SHAPES(GGML_TYPE_IQ2_XS);
        MOE_D1_SHAPES(GGML_TYPE_IQ2_S);
        MOE_D1_SHAPES(GGML_TYPE_IQ3_XXS);
        MOE_D1_SHAPES(GGML_TYPE_IQ3_S);
        MOE_D1_SHAPES(GGML_TYPE_IQ4_NL);
        default: GGML_ABORT("unsupported decode-once MoE type");
    }
#undef MOE_SW_SHAPES
#undef MOE_D1_SHAPES
#undef MOE_D1_ARGS
    if (mode == 2) {
        moe_grouped_check<<<(count + 255)/256, 256, 0, stream>>>(
                (const uint32_t *) reference.get(), (const uint32_t *) dst, (int) count);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, table, type, act_q8, ids, dst, n_in, n_out, n_ids, n_tokens, channels, ids_stride, route_hot, route_want_hot);
    return false;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// [MOEGAP MISSLIST] miss pass over the plan's compact list: grid (row tiles, slices); slice y takes list entries
// y, y + slices, ... so a pass with nothing to do is one load per block. Per route the dot code, lane split and
// reduction are those of the plain kernel (moe_d1_rows / moe_hitg_rows), so every output keeps its bits.
template <ggml_type type, int c_warps, int c_rows, bool c_fused, int c_lanes = 32>
__launch_bounds__(c_warps*32, 768/(c_warps*32))
static __global__ void mul_mat_vec_q_moe_list(const moe_miss_list * list,
        const void * const * table, const void * const * gate_table, const block_q8_1 * vy, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int act_channels,
        const int stride_col_y, const int stride_channel_y, const int stride_col_dst, const int stride_channel_dst,
        const int n_ids) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    ggml_cuda_pdl_sync();
    const int n = list->n;
    const int wrow0 = (blockIdx.x*c_warps + threadIdx.y)*((32/c_lanes)*c_rows);
    if ((int) blockIdx.y >= n || wrow0 >= nrows_x) {
        return;
    }
    const int row0 = wrow0 + (c_lanes < 32 ? (int) (threadIdx.x / c_lanes)*c_rows : 0);
    const int blocks_per_row_x = ncols_x / qk;
    for (int j = blockIdx.y; j < n; j += gridDim.y) {
        const int e = list->expert[j];
        unsigned long long left = list->routes[j];
        const void * vx = table[e];
        const void * vg = c_fused ? gate_table[e] : nullptr;
        while (left != 0) {
            const block_q8_1 * y[4];
            float * out[4];
            int m = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < 2 && left != 0) {
                    const int r = __ffsll((long long) left) - 1;
                    left &= left - 1;
                    const int t = r / n_ids;
                    const int k = r - t*n_ids;
                    y[q]   = vy + (k % act_channels)*stride_channel_y + t*stride_col_y;
                    out[q] = dst + k*stride_channel_dst + t*stride_col_dst;
                    ++m;
                } else {
                    y[q]   = vy;
                    out[q] = dst;
                }
            }
            if constexpr (c_fused) {
                if (m == 2) {
                    moe_hitg_rows<type, c_rows, 2, false>(vx, vg, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, nullptr);
                } else {
                    moe_hitg_rows<type, c_rows, 1, false>(vx, vg, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, nullptr);
                }
            } else if constexpr (c_lanes < 32) {
                if (m == 2) {
                    moe_sw_rows<type, c_lanes, c_rows, 2>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x);
                } else {
                    moe_sw_rows<type, c_lanes, c_rows, 1>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x);
                }
            } else {
                if (m == 2) {
                    moe_d1_rows<type, c_rows, 2, false>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, nullptr);
                } else {
                    moe_d1_rows<type, c_rows, 1, false>(vx, y, out, row0, nrows_x, blocks_per_row_x, stride_row_x, nullptr);
                }
            }
        }
    }
    ggml_cuda_pdl_lc();
}
#endif

void ggml_cuda_moe_bits_check(const float * reference, const float * actual, int64_t count, cudaStream_t stream) {
    moe_grouped_check<<<(count + 255)/256, 256, 0, stream>>>((const uint32_t *) reference, (const uint32_t *) actual, (int) count);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_moe_table_mmv_list_supported(ggml_type type, bool fused, int64_t n_in, int64_t n_ids, int64_t n_tokens,
        int64_t channels) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool gu = type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
                    type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S;
    const bool t = gu || (!fused && (type == GGML_TYPE_Q2_0 || type == GGML_TYPE_IQ4_NL));
    return t && n_tokens >= 1 && n_ids >= 1 && n_ids*n_tokens <= 64 && channels >= 1 && channels <= n_ids &&
           n_in >= 1 && n_in <= INT_MAX / 2 && n_in % ggml_blck_size(type) == 0;
#else
    GGML_UNUSED_VARS(type, fused, n_in, n_ids, n_tokens, channels);
    return false;
#endif
}

void ggml_cuda_moe_table_mmv_list(ggml_backend_cuda_context & ctx, const moe_miss_list * list,
        const void * const * table, const void * const * gate_table, ggml_type type, const char * act_q8, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens, int64_t channels) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_ASSERT(ggml_cuda_moe_table_mmv_list_supported(type, gate_table != nullptr, n_in, n_ids, n_tokens, channels));
    static const int slices = [] {
        const char * e = getenv("GGML_MOE_MISS_LIST_SLICES");
        return e ? std::max(1, std::min(MOE_MISS_LIST_MAX, atoi(e))) : 4;
    }();
    constexpr int c_warps = 4, c_rows = 2;
    const int s11 = (int) (GGML_PAD(n_in, MATRIX_ROW_PADDING) / QK8_1);
    const int stride_row_x = (int) (ggml_row_size(type, n_in) / ggml_type_size(type));
    const ggml_cuda_kernel_launch_params params(dim3((n_out + c_warps*c_rows - 1)/(c_warps*c_rows), slices),
            dim3(32, c_warps), 0, ctx.stream());
    const ggml_cuda_kernel_launch_params params_sw(dim3((n_out + c_warps*4*c_rows - 1)/(c_warps*4*c_rows), slices),
            dim3(32, c_warps), 0, ctx.stream());
#define MOE_LIST_ARGS list, table, gate_table, (const block_q8_1 *) act_q8, dst, (int) n_in, (int) n_out, stride_row_x, \
        (int) channels, (int) channels*s11, s11, (int) (n_ids*n_out), (int) n_out, (int) n_ids
#define MOE_LIST_CASE(T) \
    case T: \
        if (gate_table) { \
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_list<T, c_warps, c_rows, true>, params, MOE_LIST_ARGS); \
        } else { \
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_list<T, c_warps, c_rows, false>, params, MOE_LIST_ARGS); \
        } \
        break
    switch (type) {
        MOE_LIST_CASE(GGML_TYPE_IQ2_XXS);
        MOE_LIST_CASE(GGML_TYPE_IQ2_XS);
        MOE_LIST_CASE(GGML_TYPE_IQ2_S);
        MOE_LIST_CASE(GGML_TYPE_IQ3_XXS);
        MOE_LIST_CASE(GGML_TYPE_IQ3_S);
        // down types: the sub-warp rows (8 lanes x 2 rows, bit-identical) when GGML_MOE_DOWN_SW is on
        case GGML_TYPE_Q2_0:
            GGML_ASSERT(!gate_table);
            if (ggml_cuda_moe_down_sw_on(type)) {
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_list<GGML_TYPE_Q2_0, c_warps, c_rows, false, 8>, params_sw, MOE_LIST_ARGS);
            } else {
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_list<GGML_TYPE_Q2_0, c_warps, c_rows, false>, params, MOE_LIST_ARGS);
            }
            break;
        case GGML_TYPE_IQ4_NL:
            GGML_ASSERT(!gate_table);
            if (ggml_cuda_moe_down_sw_on(type)) {
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_list<GGML_TYPE_IQ4_NL, c_warps, c_rows, false, 8>, params_sw, MOE_LIST_ARGS);
            } else {
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_list<GGML_TYPE_IQ4_NL, c_warps, c_rows, false>, params, MOE_LIST_ARGS);
            }
            break;
        default: GGML_ABORT("unsupported miss-list type");
    }
#undef MOE_LIST_CASE
#undef MOE_LIST_ARGS
    CUDA_CHECK(cudaGetLastError());
    GGML_UNUSED(n_tokens);
#else
    GGML_UNUSED_VARS(ctx, list, table, gate_table, type, act_q8, dst, n_in, n_out, n_ids, n_tokens, channels);
    GGML_ABORT("miss-list kernel not built");
#endif
}

// [MOEGAP HITG] GGML_MOE_HIT_FUSED: 0 off, 1 on, check = also run the plain up and gate kernels and trap on any
// bit difference. GGML_MOE_HIT_FUSED_SHAPE: warps x rows per warp, s = shared-memory codebook (4x2, 8x2, 4x1, 8x1,
// 4x2s, 8x2s, 8x1s; default 4x2). Members are taken two tokens at a time. Gate/up types of Flash-Next only.
// Sub-warp shapes (HITGSW): swLxR[gG][wW] = L lanes per row x R rows per lane group, G tokens per weight read
// (default 2), W warps per block (default 4): sw16x2, sw16x2g4, sw8x2, sw8x2g4, sw16x4, sw16x1g4, sw16x2w8,
// sw16x1g4w16 (32 rows per 512-thread block), sw16x2g4w8 (32 rows per 256-thread block), sw16x1g4s and sw16x2s
// (shared-memory codebook); auto = per type and width.
int ggml_cuda_moe_hit_fused_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_MOE_HIT_FUSED");
        if (!e) {
            return 0;
        }
        return strcmp(e, "check") == 0 ? 2 : atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

bool ggml_cuda_moe_table_mmv_hitg_supported(ggml_type type, int64_t n_in, int64_t n_out, int64_t n_ids,
        int64_t n_tokens, int64_t channels, int64_t ids_stride) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool t = type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
                   type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S;
    return t && ggml_cuda_moe_hit_fused_mode() != 0 && n_tokens >= 1 && n_tokens <= 8 && n_ids >= 1 &&
           n_ids*n_tokens <= 64 && channels >= 1 && channels <= n_ids && n_in >= 1 && n_in <= INT_MAX / 2 &&
           n_in % ggml_blck_size(type) == 0 && n_out >= 1 && n_out <= INT_MAX / (n_ids*n_tokens) &&
           ids_stride >= n_ids && ids_stride <= INT_MAX / n_tokens;
#else
    GGML_UNUSED_VARS(type, n_in, n_out, n_ids, n_tokens, channels, ids_stride);
    return false;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// shape index as GGML_MOE_HIT_FUSED_SHAPE's name list (0 = default 4x2); used by the op below
static void moe_hitg_dispatch(int shape, const void * const * up_table, const void * const * gate_table, ggml_type type,
        const char * act_q8, const int32_t * ids, float * dst, int64_t n_in, int64_t n_out, int64_t n_ids,
        int64_t n_tokens, int64_t channels, int64_t ids_stride, const uint8_t * m0, const uint8_t * m1, int want,
        cudaStream_t stream) {
#define MOE_HITG_ARGS up_table, gate_table, act_q8, ids, dst, n_in, n_out, n_ids, n_tokens, channels, ids_stride, m0, m1, want, stream
#define MOE_HITG_SHAPES(T) \
    case T: \
        switch (shape) { \
            case 1:  moe_hitg_launch<T, 8, 2, 2>(MOE_HITG_ARGS); break; \
            case 2:  moe_hitg_launch<T, 4, 1, 2>(MOE_HITG_ARGS); break; \
            case 3:  moe_hitg_launch<T, 8, 1, 2>(MOE_HITG_ARGS); break; \
            case 4:  moe_hitg_launch<T, 4, 2, 2, true>(MOE_HITG_ARGS); break; \
            case 5:  moe_hitg_launch<T, 8, 2, 2, true>(MOE_HITG_ARGS); break; \
            case 6:  moe_hitg_launch<T, 8, 1, 2, true>(MOE_HITG_ARGS); break; \
            case 7:  moe_hitg_sw_launch<T, 4, 16, 2, 2>(MOE_HITG_ARGS); break; \
            case 8:  moe_hitg_sw_launch<T, 4, 16, 2, 4>(MOE_HITG_ARGS); break; \
            case 9:  moe_hitg_sw_launch<T, 4, 8, 2, 2>(MOE_HITG_ARGS); break; \
            case 10: moe_hitg_sw_launch<T, 4, 8, 2, 4>(MOE_HITG_ARGS); break; \
            case 11: moe_hitg_sw_launch<T, 4, 16, 4, 2>(MOE_HITG_ARGS); break; \
            case 12: moe_hitg_sw_launch<T, 4, 16, 1, 4>(MOE_HITG_ARGS); break; \
            case 13: moe_hitg_sw_launch<T, 8, 16, 2, 2>(MOE_HITG_ARGS); break; \
            case 14: moe_hitg_sw_launch<T, 16, 16, 1, 4>(MOE_HITG_ARGS); break; \
            case 15: moe_hitg_sw_launch<T, 8, 16, 2, 4>(MOE_HITG_ARGS); break; \
            case 16: moe_hitg_sw_launch<T, 4, 16, 1, 4, true>(MOE_HITG_ARGS); break; \
            case 17: moe_hitg_sw_launch<T, 4, 16, 2, 2, true>(MOE_HITG_ARGS); break; \
            default: moe_hitg_launch<T, 4, 2, 2>(MOE_HITG_ARGS); break; \
        } \
        break
    switch (type) {
        MOE_HITG_SHAPES(GGML_TYPE_IQ2_XXS);
        MOE_HITG_SHAPES(GGML_TYPE_IQ2_XS);
        MOE_HITG_SHAPES(GGML_TYPE_IQ2_S);
        MOE_HITG_SHAPES(GGML_TYPE_IQ3_XXS);
        MOE_HITG_SHAPES(GGML_TYPE_IQ3_S);
        default: GGML_ABORT("unsupported fused hit type");
    }
#undef MOE_HITG_SHAPES
#undef MOE_HITG_ARGS
}

#endif

void ggml_cuda_moe_table_mmv_hitg(ggml_backend_cuda_context & ctx,
        const void * const * up_table, const void * const * gate_table, ggml_type type, const char * act_q8,
        const int32_t * ids, float * dst, int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens,
        int64_t channels, int64_t ids_stride, const uint8_t * m0, const uint8_t * m1, int want) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_ASSERT(ggml_cuda_moe_table_mmv_hitg_supported(type, n_in, n_out, n_ids, n_tokens, channels, ids_stride));
    static const int shape = [] {
        const char * e = getenv("GGML_MOE_HIT_FUSED_SHAPE");
        static const char * const names[] = { "4x2", "8x2", "4x1", "8x1", "4x2s", "8x2s", "8x1s",
                                              "sw16x2", "sw16x2g4", "sw8x2", "sw8x2g4", "sw16x4", "sw16x1g4", "sw16x2w8",
                                              "sw16x1g4w16", "sw16x2g4w8", "sw16x1g4s", "sw16x2s" };
        for (int i = 0; e && i < 18; ++i) {
            if (strcmp(e, names[i]) == 0) {
                return i;
            }
        }
        return e && strcmp(e, "auto") == 0 ? -1 : 0;
    }();
    // "auto": the fastest shape per weight type and width (RTX 3090):
    // sw16x1g4 everywhere except IQ3_S at 3 or fewer words, where 4x2s is. Every shape has the same bits.
    const int use = shape >= 0 ? shape : (type == GGML_TYPE_IQ3_S && n_tokens <= 3) ? 4 : 12;
    cudaStream_t stream = ctx.stream();
    moe_hitg_dispatch(use, up_table, gate_table, type, act_q8, ids, dst, n_in, n_out, n_ids, n_tokens, channels,
            ids_stride, m0, m1, want, stream);
    CUDA_CHECK(cudaGetLastError());
    if (ggml_cuda_moe_hit_fused_mode() == 2) {
        // the plain kernel on every route of both tables, then compare the routes of this pass
        const int64_t count = n_out*n_ids*n_tokens;
        ggml_cuda_pool_alloc<float> ref_up(ctx.pool(), (size_t) count);
        ggml_cuda_pool_alloc<float> ref_gate(ctx.pool(), (size_t) count);
        ggml_cuda_moe_table_mmv(up_table, type, act_q8, ids, ref_up.get(), n_in, n_out, n_ids, n_tokens, channels, ids_stride, stream);
        ggml_cuda_moe_table_mmv(gate_table, type, act_q8, ids, ref_gate.get(), n_in, n_out, n_ids, n_tokens, channels, ids_stride, stream);
        moe_hitg_check_kernel<<<(count + 255)/256, 256, 0, stream>>>(ref_up.get(), ref_gate.get(), dst, ids, m0, m1, want,
                (int) n_out, (int) n_ids, (int) n_tokens, (int) ids_stride);
        CUDA_CHECK(cudaGetLastError());
    }
#else
    GGML_UNUSED_VARS(ctx, up_table, gate_table, type, act_q8, ids, dst, n_in, n_out, n_ids, n_tokens, channels, ids_stride, m0, m1, want);
    GGML_ABORT("fused hit kernel not built");
#endif
}

template <ggml_type type>
static void ggml_cuda_moe_cache_mmv_fused_t(
        const void * up_pool, const void * gate_pool, const char * act_q8,
        const int32_t * up_ids_dev, const int32_t * gate_ids_dev,
        const int32_t * act_ids_dev, float * dst_dev,
        int64_t n_in, int64_t n_out, int64_t slot_stride_bytes,
        int64_t n_hits, int64_t act_rows, float up_min, float up_max,
        float gate_min, float gate_max, cudaStream_t stream) {
    const int64_t ts0 = ggml_type_size(type);
    const int64_t ne10_padded = GGML_PAD(n_in, MATRIX_ROW_PADDING);
    const int64_t s01 = ggml_row_size(type, n_in) / ts0;
    const int64_t s02 = slot_stride_bytes / ts0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s12 = act_rows * s11;

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const float inf = std::numeric_limits<float>::infinity();
    ggml_cuda_mm_fusion_args_device fusion_local{};
    fusion_local.gate   = gate_pool;
    fusion_local.glu_op = GGML_GLU_OP_SWIGLU;
    if (up_min == -inf && up_max == inf &&
        gate_min == -inf && gate_max == inf) {
        mul_mat_vec_q_moe_launch<type, true, false>(
            up_pool, act_q8, up_ids_dev, act_ids_dev,
            gate_ids_dev, fusion_local, dst_dev, n_in,
            init_fastdiv_values(act_rows), n_out,
            s01, s12, n_out, s02, s11, n_out,
            1, n_hits, warp_size, n_hits,
            up_min, up_max, gate_min, gate_max, stream);
    } else {
        mul_mat_vec_q_moe_launch<type, true, true>(
            up_pool, act_q8, up_ids_dev, act_ids_dev,
            gate_ids_dev, fusion_local, dst_dev, n_in,
            init_fastdiv_values(act_rows), n_out,
            s01, s12, n_out, s02, s11, n_out,
            1, n_hits, warp_size, n_hits,
            up_min, up_max, gate_min, gate_max, stream);
    }
}

void ggml_cuda_moe_cache_mmv_fused(
        const void * up_pool, const void * gate_pool, ggml_type type0,
        const char * act_q8, const int32_t * up_ids_dev,
        const int32_t * gate_ids_dev, const int32_t * act_ids_dev,
        float * dst_dev, int64_t n_in, int64_t n_out,
        int64_t slot_stride_bytes, int64_t n_hits, int64_t act_rows,
        float up_min, float up_max, float gate_min, float gate_max,
        cudaStream_t stream) {
    const int64_t ts0 = ggml_type_size(type0);
    GGML_ASSERT(slot_stride_bytes % ts0 == 0);

#define MOE_CACHE_MMV_FUSED_CASE(type_name) \
        case type_name: \
            ggml_cuda_moe_cache_mmv_fused_t<type_name>( \
                up_pool, gate_pool, act_q8, up_ids_dev, gate_ids_dev, \
                act_ids_dev, dst_dev, n_in, n_out, slot_stride_bytes, \
                n_hits, act_rows, up_min, up_max, gate_min, gate_max, \
                stream); \
            break
    switch (type0) {
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q1_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q2_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q4_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q4_1);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q5_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q5_1);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q8_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_MXFP4);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q2_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q3_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q4_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q5_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q6_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ2_XXS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ2_XS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ2_S);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ3_XXS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ3_S);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ1_S);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ1_M);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ4_NL);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ4_XS);
        default:
            GGML_ABORT("unsupported fused MoE cache type");
    }
#undef MOE_CACHE_MMV_FUSED_CASE
}

// fork: keep the ordinary MMVQ lane partition and reductions when the expert outputs stay in shared memory.
template <ggml_type type>
static __global__ void mul_mat_vec_q_moe_sum(
        const void * matrix, const block_q8_1 * activation, const int32_t * ids,
        const float * weights, const float * scales, float * dst,
        const int ncols, const int nrows, const int nexperts, const int nselected,
        const int64_t stride_row, const int64_t stride_expert, const int stride_activation) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = calc_nwarps(type, 1, MMVQ_PARAMETERS_GENERIC);
    constexpr int rows = 4;
    constexpr int parallel = 2;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;
    constexpr auto vec_dot = get_vec_dot_q_cuda(type);
    const int slot_local = threadIdx.y / nwarps;
    const int warp = threadIdx.y % nwarps;
    const int tid = warp * warp_size + threadIdx.x;
    const int row0 = blockIdx.x * rows;
    __shared__ float partial[parallel][nwarps - 1 > 0 ? nwarps - 1 : 1][rows][warp_size];
    __shared__ float weighted[32][rows];

    for (int slot0 = 0; slot0 < nselected; slot0 += parallel) {
        const int slot = slot0 + slot_local;
        const int expert = slot < nselected ? ids[slot] : -1;
        float sums[rows] = {};
        if (expert >= 0 && expert < nexperts) {
            const block_q8_1 * y = activation + slot * stride_activation;
            for (int kbx = tid / (qi / vdr); kbx < ncols / qk; kbx += blocks_per_iter) {
                const int kby = kbx * (qk / QK8_1);
                const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
                for (int row = 0; row < rows; ++row) {
                    if (row0 + row < nrows) {
                        sums[row] += vec_dot(matrix, y + kby,
                                expert * stride_expert + (row0 + row) * stride_row + kbx, kqs);
                    }
                }
            }
        }
        if (warp > 0) {
#pragma unroll
            for (int row = 0; row < rows; ++row) {
                partial[slot_local][warp - 1][row][threadIdx.x] = sums[row];
            }
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int row = 0; row < rows; ++row) {
#pragma unroll
                for (int w = 0; w < nwarps - 1; ++w) {
                    sums[row] += partial[slot_local][w][row][threadIdx.x];
                }
                const float value = warp_reduce_sum<warp_size>(sums[row]);
                if (threadIdx.x == 0 && slot < nselected) {
                    const float scaled = scales ? __fmul_rn(value, scales[slot]) : value;
                    weighted[slot][row] = __fmul_rn(scaled, weights[slot]);
                }
            }
        }
        __syncthreads();
    }
    if (threadIdx.y == 0) {
#pragma unroll
        for (int row = 0; row < rows; ++row) {
            // SUM_ROWS assigns one selected expert to each lane for top-k <= 32.
            float value = threadIdx.x < nselected ? __fadd_rn(0.0f, weighted[threadIdx.x][row]) : 0.0f;
            value = warp_reduce_sum<warp_size>(value);
            if (threadIdx.x == 0 && row0 + row < nrows) {
                dst[row0 + row] = value;
            }
        }
    }
}

bool ggml_cuda_moe_sum_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
            return true;
        default:
            return false;
    }
}

void ggml_cuda_mul_mat_vec_q_moe_sum(ggml_backend_cuda_context & ctx,
        const ggml_tensor * matrix, const ggml_tensor * activation, const ggml_tensor * ids,
        const ggml_tensor * weights, const ggml_tensor * scales, ggml_tensor * dst) {
    const int64_t padded = GGML_PAD(activation->ne[0], MATRIX_ROW_PADDING);
    const size_t q8_bytes = padded * activation->ne[1] * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8(ctx.pool(), q8_bytes);
    quantize_row_q8_1_cuda((const float *) activation->data, nullptr, q8.get(), matrix->type,
            activation->ne[0], activation->nb[1] / sizeof(float), activation->nb[2] / sizeof(float),
            activation->nb[3] / sizeof(float), padded, activation->ne[1], 1, 1, ctx.stream());
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    GGML_ASSERT(cc == 800 || cc == 860);
    const dim3 blocks((matrix->ne[1] + 3) / 4);
#define MOE_SUM_CASE(type_name) \
    case type_name: { \
        const dim3 threads(ggml_cuda_info().devices[ctx.device].warp_size, 2 * calc_nwarps(type_name, 1, MMVQ_PARAMETERS_GENERIC)); \
        mul_mat_vec_q_moe_sum<type_name><<<blocks, threads, 0, ctx.stream()>>>( \
            matrix->data, (const block_q8_1 *) q8.get(), (const int32_t *) ids->data, \
            (const float *) weights->data, scales ? (const float *) scales->data : nullptr, (float *) dst->data, \
            matrix->ne[0], matrix->ne[1], matrix->ne[2], ids->ne[0], \
            matrix->nb[1] / ggml_type_size(type_name), matrix->nb[2] / ggml_type_size(type_name), padded / QK8_1); \
        break; \
    }
    switch (matrix->type) {
        MOE_SUM_CASE(GGML_TYPE_Q2_0)
        MOE_SUM_CASE(GGML_TYPE_PQ2_0)
        MOE_SUM_CASE(GGML_TYPE_Q2_K)
        MOE_SUM_CASE(GGML_TYPE_IQ2_XXS)
        MOE_SUM_CASE(GGML_TYPE_IQ2_XS)
        MOE_SUM_CASE(GGML_TYPE_IQ2_S)
        default: GGML_ABORT("unsupported MoE reduction type");
    }
#undef MOE_SUM_CASE
}
