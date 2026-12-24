#include "common.cuh"
#include "lightning-indexer.cuh"
#include "q4p-mu.cuh"
#include "qsa-prefill-tc.cuh"
#include "qsa-prefill-q8-tc.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "mma.cuh"

#include <cctype>

// (fork) the mask value of key i_kv in a token's mask row: an F16 row (mrange == 0), an I32 pair [lo, hi)
// (mrange == 2), or an I32 quad [lo0, hi0, lo1, hi1) (mrange == 4, windowed SWA + sinks).
static __device__ __forceinline__ float lightning_indexer_mask(const half * m_row, const int64_t i_kv, const int mrange) {
    if (mrange != 0) {
        const int * r = (const int *) m_row;
        const bool in0 = i_kv >= r[0] && i_kv < r[1];
        if (mrange == 4) {
            return (in0 || (i_kv >= r[2] && i_kv < r[3])) ? 0.0f : -INFINITY;
        }
        return in0 ? 0.0f : -INFINITY;
    }
    return __half2float(m_row[i_kv]);
}

static __device__ __forceinline__ bool lightning_indexer_range_overlaps(const int * r, const int mrange, const int64_t tile_lo, const int64_t tile_hi) {
    if (r[0] < r[1] && r[0] < tile_hi && r[1] > tile_lo) {
        return true;
    }
    if (mrange == 4 && r[2] < r[3] && r[2] < tile_hi && r[3] > tile_lo) {
        return true;
    }
    return false;
}

// Finite f16 ends at 65504. Narrowing a larger value, or a nonfinite one, becomes inf.
static __device__ __forceinline__ bool lightning_indexer_f16_overflow(float v) {
    return !(fabsf(v) <= 65504.0f);
}

static __device__ __forceinline__ bool lightning_indexer_f16_overflow(float4 v) {
    return lightning_indexer_f16_overflow(v.x) || lightning_indexer_f16_overflow(v.y) ||
           lightning_indexer_f16_overflow(v.z) || lightning_indexer_f16_overflow(v.w);
}

// Masked keys are -inf. score + -inf is NaN when the score is NaN or +inf, which a zero
// head weight turns an overflowed dot into (0 * inf). A finite mask stays score + mask,
// so an unmasked key keeps the bits it had.
static __device__ __forceinline__ float lightning_indexer_add_mask(float score, float mask) {
    return mask == -INFINITY ? mask : score + mask;
}

// In-range values keep the half round trip. Values that do not fit stay f32.
static __device__ __forceinline__ float lightning_indexer_widen_f16(float v) {
    return lightning_indexer_f16_overflow(v) ? v : __half2float(__float2half(v));
}

// A half that is already inf. Used where K is stored as half, so the float magnitude is gone.
static __device__ __forceinline__ bool lightning_indexer_half_inf(const half2 h[2]) {
    return isinf(__low2float(h[0])) || isinf(__high2float(h[0])) || isinf(__low2float(h[1])) || isinf(__high2float(h[1]));
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(TURING_MMA_AVAILABLE)
// (fork) our wmma decode kernel stays the NVIDIA default (bit-identical to v0.6.3); upstream's
// lightning_indexer_kernel_mma is used on AMD and, with GGML_CUDA_LI_MMA=1, on NVIDIA. The prefill kernel uses wmma too.

typedef union {
    int2 i2;
    half2 h2[2];
} half4;

// TODO add support for AMD cards via rocWMMA
#include <mma.h>
namespace wmma = nvcuda::wmma;

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_wmma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, int mrange
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int HEADS_PER_INNER_LOOP = 8;
    constexpr int K_EMBD_PER_INNER_LOOP = 16;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each block processes K_VECS_PER_BLOCK K vectors
    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load weights and first Q tile to shared memory

    __shared__ float w_shared[N_HEAD];
    __shared__ int2  q_shared_h[HEADS_PER_INNER_LOOP][N_EMBD_PADDED / 4];

    if (tid < N_HEAD) {
        w_shared[tid] = w_base[tid];
    }

    // total number of half4 elements in HEADS_PER_INNER_LOOP x N_EMBD Q tile
    constexpr int N_Q_TILE = HEADS_PER_INNER_LOOP * (N_EMBD / 4);
    // number of registers needed in each thread to store Q tile in thread block
    constexpr int N_Q_NEXT = (N_Q_TILE + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    // Queries that do not fit in f16. The tensor-core dot would be inf; the store recomputes those in f32.
    bool q_big = false;

#pragma unroll
    for (int i_q = tid; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
        const int i_head = i_q / (N_EMBD / 4);
        const int i_embd = i_q % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        q_big = q_big || lightning_indexer_f16_overflow(q);
        half4 q_packed;
        q_packed.h2[0] = __float22half2_rn(make_float2(q.x, q.y));
        q_packed.h2[1] = __float22half2_rn(make_float2(q.z, q.w));
        q_shared_h[i_head][i_embd] = q_packed.i2;
    }

    // phase 2 - load (and dequantize if needed) K to shared mem

    __shared__ half2 k_shared_h[K_VECS_PER_BLOCK][N_EMBD_PADDED / 4][2];

    constexpr int n_k = K_VECS_PER_BLOCK * (N_EMBD / 4);

    if constexpr (TYPE_K == GGML_TYPE_F16) {
#pragma unroll
        for (int i_k = tid; i_k < n_k; i_k += THREADS_PER_BLOCK) {
            const int i_k_vec = i_k / (N_EMBD / 4);
            const int i_embd = i_k % (N_EMBD / 4);
            const int i_kv = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_base = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2*) &k_shared_h[i_k_vec][i_embd] = k_base[i_embd];
                q_big = q_big || lightning_indexer_half_inf(k_shared_h[i_k_vec][i_embd]);
            } else {
                *(int2*) &k_shared_h[i_k_vec][i_embd] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
#pragma unroll
        for (int i_k = tid; i_k < n_k; i_k += THREADS_PER_BLOCK) {
            const int i_k_vec = i_k / (N_EMBD / 4);
            const int i_embd = i_k % (N_EMBD / 4);
            const int i_kv = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_shared_h[i_k_vec][i_embd][0], i_embd * 4);
                // A fp16 scale times a quant can be finite in f32 and inf in f16. The recompute below uses the f32 value.
                q_big = q_big || lightning_indexer_half_inf(k_shared_h[i_k_vec][i_embd]);
            } else {
                *(int2*) &k_shared_h[i_k_vec][i_embd] = make_int2(0, 0);
            }
        }
    }

    __syncthreads();

    // phase 3 - calculate lightning indexer scores

    __shared__ float qk_shared[WARPS_PER_BLOCK][HEADS_PER_INNER_LOOP][K_VECS_PER_BLOCK];

    // load K fragment
    wmma::fragment<wmma::matrix_b, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, half, wmma::col_major> frag_k;
    wmma::load_matrix_sync(frag_k, (half*) &k_shared_h[0][i_warp * K_EMBD_PER_INNER_LOOP / 4], N_EMBD_PADDED);

    float score_k = 0.0f;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += HEADS_PER_INNER_LOOP) {
        const int i_head_next = i_head_0 + HEADS_PER_INNER_LOOP;

        // we don't use accumulator for anything, fill it with zeros
        wmma::fragment<wmma::accumulator, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, float> frag_acc;
        wmma::fill_fragment(frag_acc, 0.0f);

        // load Q fragment
        wmma::fragment<wmma::matrix_a, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, half, wmma::row_major> frag_q;
        wmma::load_matrix_sync(frag_q, (half*) &q_shared_h[0][i_warp * K_EMBD_PER_INNER_LOOP / 4], N_EMBD_PADDED);

        // preload next Q tile to registers during matrix multiplication
        float4 q_next[N_Q_NEXT];

        if (i_head_next < N_HEAD) {
#pragma unroll
            for (int i_q = tid, i_q_next = 0; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
                const int i_head = i_head_next + i_q / (N_EMBD / 4);
                const int i_embd =               i_q % (N_EMBD / 4);
                q_next[i_q_next] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
                q_big = q_big || lightning_indexer_f16_overflow(q_next[i_q_next]);
                ++i_q_next;
            }
        }

        // perform matrix multiplication
        wmma::mma_sync(frag_acc, frag_q, frag_k, frag_acc);
        wmma::store_matrix_sync((float*) &qk_shared[i_warp][0][0], frag_acc, K_VECS_PER_BLOCK, wmma::mem_row_major);

        // make sure all threads finished using q_shared_h so we can store next tile
        __syncthreads();

        // write preloaded Q tile to shared memory
        if (i_head_next < N_HEAD) {
#pragma unroll
            for (int i_q = tid, i_q_next = 0; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
                const int i_head = i_q / (N_EMBD / 4);
                const int i_embd = i_q % (N_EMBD / 4);
                half4 q_packed;
                q_packed.h2[0] = __float22half2_rn(make_float2(q_next[i_q_next].x, q_next[i_q_next].y));
                q_packed.h2[1] = __float22half2_rn(make_float2(q_next[i_q_next].z, q_next[i_q_next].w));
                q_shared_h[i_head][i_embd] = q_packed.i2;
                ++i_q_next;
            }
        }

        // accumulate QK multiplication results from all block warps
        // (there are 256 threads in block and 256 matmul outputs)
        // TODO it will break if WARP_SIZE is not 32
        const int h = tid / K_VECS_PER_BLOCK;
        const int k = tid % K_VECS_PER_BLOCK;
        const float w_val = w_shared[i_head_0 + h];

        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            sum += qk_shared[w][h][k];
        }

        // ReLU, weight
        sum = sum > 0.0f ? sum : 0.0f;
        sum *= w_val;

        // wait until qk_shared[0] is no longer used
        __syncthreads();

        // reuse qk_shared[0] for storing partial results
        qk_shared[0][h][k] = sum;

        // wait until all threads write their results
        __syncthreads();

        // accumulate result over heads
        if (tid < K_VECS_PER_BLOCK) {
#pragma unroll
            for (int i_head = 0; i_head < HEADS_PER_INNER_LOOP; ++i_head) {
                score_k += qk_shared[0][i_head][tid];
            }
        }

        // make sure all threads finished using qk_shared
        __syncthreads();
    }

    // phase 4 - store output to VRAM

    // Every thread participates. A query or key outside finite f16 makes the tensor-core score inf.
    const int q_overflow = __syncthreads_or(q_big);

    if (tid < K_VECS_PER_BLOCK) {
        const int i_kv = start_kv + tid;
        if (i_kv < n_kv) {
            if (q_overflow) {
                // Same head order as the tensor-core path, but Q stays f32 and K is widened from its stored type.
                const char * k_row = K + i_kv*nbk2 + i_stream*nbk3;
                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                score_k = 0.0f;
                for (int h = 0; h < N_HEAD; ++h) {
                    const float * q_row = (const float *) (q_base + h*nbq1);
                    float dot = 0.0f;
                    for (int i = 0; i < N_EMBD; i += 4) {
                        float4 kv;
                        dequantize_k(k_row, &kv, i);
                        dot += q_row[i]*kv.x + q_row[i + 1]*kv.y + q_row[i + 2]*kv.z + q_row[i + 3]*kv.w;
                    }
                    score_k += (dot > 0.0f ? dot : 0.0f) * w_shared[h];
                }
            }
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = lightning_indexer_add_mask(score_k, lightning_indexer_mask(m_base, i_kv, mrange));
        }
    }
}

#else // defined(TURING_MMA_AVAILABLE)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_wmma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, int mrange
    ) {
    GGML_UNUSED_VARS(Q, K, W, M, dst,
        n_stream, n_batch, n_kv,
        nb1, nb2, nb3,
        nbq1, nbq2, nbq3,
        nbk1, nbk2, nbk3,
        nbw1, nbw2, nbw3,
        nem3, mrange);
    NO_DEVICE_CODE;
}

#endif // defined(TURING_MMA_AVAILABLE)

static __global__ void lightning_indexer_kernel_prefill(
        const float * Q, const float * K, const float * W, const half * M, float * dst,
        int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3, int64_t nem3, int mrange) {
#if defined(TURING_MMA_AVAILABLE)
    constexpr int N_QUERY = 8;
    constexpr int N_HEAD = 4;
    constexpr int N_KEY = 64;
    constexpr int N_EMBD = 128;
    constexpr int N_EMBD_PAD = N_EMBD + 8;
    constexpr int N_WARP = 8;
    constexpr int N_THREAD = N_WARP * WARP_SIZE;

    const int tid = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int q_start = blockIdx.y * N_QUERY;
    const int k_start = blockIdx.x * N_KEY;
    const int stream = blockIdx.z;

    __shared__ __align__(32) half q_shared[N_QUERY * N_HEAD][N_EMBD_PAD];
    __shared__ __align__(32) half k_shared[N_KEY][N_EMBD_PAD];
    __shared__ __align__(32) float qk_shared[N_QUERY * N_HEAD][N_KEY];
    __shared__ float w_shared[N_QUERY][N_HEAD];

    bool out_of_range = false;
    for (int i = tid; i < N_QUERY * N_HEAD * N_EMBD / 4; i += N_THREAD) {
        const int row = i / (N_EMBD / 4);
        const int embd = i % (N_EMBD / 4) * 4;
        const int query = q_start + row / N_HEAD;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (query < n_batch) {
            v = *(const float4 *) ((const char *) Q + stream * nbq3 + query * nbq2 + (row % N_HEAD) * nbq1 + embd * sizeof(float));
        }
        out_of_range |= !(fabsf(v.x) <= 65504.0f && fabsf(v.y) <= 65504.0f && fabsf(v.z) <= 65504.0f && fabsf(v.w) <= 65504.0f);
        half2 * out = (half2 *) &q_shared[row][embd];
        out[0] = __float22half2_rn(make_float2(v.x, v.y));
        out[1] = __float22half2_rn(make_float2(v.z, v.w));
    }

    for (int i = tid; i < N_KEY * N_EMBD / 4; i += N_THREAD) {
        const int key = i / (N_EMBD / 4);
        const int embd = i % (N_EMBD / 4) * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (k_start + key < n_kv) {
            v = *(const float4 *) ((const char *) K + stream * nbk3 + (k_start + key) * nbk2 + embd * sizeof(float));
        }
        out_of_range |= !(fabsf(v.x) <= 65504.0f && fabsf(v.y) <= 65504.0f && fabsf(v.z) <= 65504.0f && fabsf(v.w) <= 65504.0f);
        half2 * out = (half2 *) &k_shared[key][embd];
        out[0] = __float22half2_rn(make_float2(v.x, v.y));
        out[1] = __float22half2_rn(make_float2(v.z, v.w));
    }

    if (tid < N_QUERY * N_HEAD) {
        const int query = q_start + tid / N_HEAD;
        float weight = 0.0f;
        if (query < n_batch) {
            const float * weights = (const float *) ((const char *) W + stream * nbw3 + query * nbw1);
            weight = weights[tid % N_HEAD];
        }
        w_shared[tid / N_HEAD][tid % N_HEAD] = weight;
    }

    // Keep the float32 path's arithmetic when conversion would overflow or receive nonfinite inputs.
    if (__syncthreads_or(out_of_range)) {
        for (int i = threadIdx.y; i < N_QUERY * N_KEY; i += N_WARP) {
            const int query = q_start + i / N_KEY;
            const int key = k_start + i % N_KEY;
            if (query >= n_batch || key >= n_kv) {
                continue;
            }
            const float4 k = *(const float4 *) ((const char *) K + stream * nbk3 + key * nbk2 + threadIdx.x * sizeof(float4));
            float score = 0.0f;
            for (int head = 0; head < N_HEAD; ++head) {
                const float4 q = *(const float4 *) ((const char *) Q + stream * nbq3 + query * nbq2 + head * nbq1 + threadIdx.x * sizeof(float4));
                float dot = 0.0f;
                ggml_cuda_mad(dot, q.x, k.x);
                ggml_cuda_mad(dot, q.y, k.y);
                ggml_cuda_mad(dot, q.z, k.z);
                ggml_cuda_mad(dot, q.w, k.w);
                dot = warp_reduce_sum(dot);
                if (threadIdx.x == 0) {
                    score += (dot > 0.0f ? dot : 0.0f) * w_shared[i / N_KEY][head];
                }
            }
            if (threadIdx.x == 0) {
                const half * mask = (const half *) ((const char *) M + (stream % nem3) * nbm3 + query * nbm1);
                float * out = (float *) ((char *) dst + stream * nb3 + query * nb1);
                out[key] = lightning_indexer_add_mask(score, lightning_indexer_mask(mask, key, mrange));
            }
        }
        return;
    }

    const int row = (threadIdx.y / 4) * 16;
    const int key = (threadIdx.y % 4) * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

#pragma unroll
    for (int embd = 0; embd < N_EMBD; embd += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_q;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_k;
        wmma::load_matrix_sync(frag_q, &q_shared[row][embd], N_EMBD_PAD);
        wmma::load_matrix_sync(frag_k, &k_shared[key][embd], N_EMBD_PAD);
        wmma::mma_sync(acc, frag_q, frag_k, acc);
    }
    wmma::store_matrix_sync(&qk_shared[row][key], acc, N_KEY, wmma::mem_row_major);

    __syncthreads();

    for (int i = tid; i < N_QUERY * N_KEY; i += N_THREAD) {
        const int query = i / N_KEY;
        const int key_out = k_start + i % N_KEY;
        if (q_start + query < n_batch && key_out < n_kv) {
            float score = 0.0f;
#pragma unroll
            for (int head = 0; head < N_HEAD; ++head) {
                const float qk = qk_shared[query * N_HEAD + head][i % N_KEY];
                score += (qk > 0.0f ? qk : 0.0f) * w_shared[query][head];
            }
            const half * mask = (const half *) ((const char *) M + (stream % nem3) * nbm3 + (q_start + query) * nbm1);
            float * out = (float *) ((char *) dst + stream * nb3 + (q_start + query) * nb1);
            out[key_out] = lightning_indexer_add_mask(score, lightning_indexer_mask(mask, key_out, mrange));
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_batch, n_kv, nb1, nb3,
        nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange);
    NO_DEVICE_CODE;
#endif
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, int mrange
    ) {
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    // (fork) Queries or keys that do not fit in f16. The tensor-core dot would be inf; the store recomputes those in f32.
    bool q_big = false;

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
                q_big = q_big || lightning_indexer_half_inf((const half2 *) &k_shared[i_k_vec][i_embd4*4]);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
                // A fp16 scale times a quant can be finite in f32 and inf in f16. The recompute below uses the f32 value.
                q_big = q_big || lightning_indexer_half_inf((const half2 *) &k_shared[i_k_vec][i_embd4*4]);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        q_big = q_big || lightning_indexer_f16_overflow(q);
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
                q_big = q_big || lightning_indexer_f16_overflow(q_next[j]);
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    // Every thread participates. A query or key outside finite f16 makes the tensor-core score inf.
    const int q_overflow = __syncthreads_or(q_big);

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            float score_k = score_shared[i_kv_local];
            if (q_overflow) {
                // Same head order as the tensor-core path, but Q stays f32 and K is widened from its stored type.
                const char * k_row = K + i_kv*nbk2 + i_stream*nbk3;
                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                score_k = 0.0f;
                for (int h = 0; h < N_HEAD; ++h) {
                    const float * q_row = (const float *) (q_base + h*nbq1);
                    float dot = 0.0f;
                    for (int i = 0; i < N_EMBD; i += 4) {
                        float4 kv;
                        dequantize_k(k_row, &kv, i);
                        dot += q_row[i]*kv.x + q_row[i + 1]*kv.y + q_row[i + 2]*kv.z + q_row[i + 3]*kv.w;
                    }
                    score_k += (dot > 0.0f ? dot : 0.0f) * w_shared[h];
                }
            }
            dst_base[i_kv] = lightning_indexer_add_mask(score_k, lightning_indexer_mask(m_base, i_kv, mrange));
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, int mrange,
        const int32_t * K_rows = nullptr // [ROUNDFIX] key i is row K_rows[i] (stride nbk2) of K, one stream only
    ) {

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int F4_PER_LANE = N_EMBD / (WARP_SIZE * 4);
    static_assert(N_EMBD % (WARP_SIZE * 4) == 0, "N_EMBD must be a multiple of 128");

    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP][F4_PER_LANE];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const int64_t i_row = K_rows != nullptr ? (int64_t) K_rows[i_kv] : (int64_t) i_kv;
                const float4 * k_base = (const float4 *) ((const char *) K + i_row*nbk2 + i_stream*nbk3);
#pragma unroll
                for (int f = 0; f < F4_PER_LANE; ++f) {
                    k_reg_f[k][f] = k_base[f * WARP_SIZE + i_lane];
                }
            } else {
#pragma unroll
                for (int f = 0; f < F4_PER_LANE; ++f) {
                    k_reg_f[k][f] = make_float4(0, 0, 0, 0);
                }
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const int64_t i_row = K_rows != nullptr ? (int64_t) K_rows[i_kv] : (int64_t) i_kv;
                const void * k_base = (const void *) ((const char *) K + i_row*nbk2 + i_stream*nbk3);
#pragma unroll
                for (int f = 0; f < F4_PER_LANE; ++f) {
                    dequantize_k(k_base, &k_reg_f[k][f], (f * WARP_SIZE + i_lane) * 4);
                }
            } else {
#pragma unroll
                for (int f = 0; f < F4_PER_LANE; ++f) {
                    k_reg_f[k][f] = make_float4(0, 0, 0, 0);
                }
            }
        }
    }

    // fork: a grid with fewer y blocks than tokens (GGML_CUDA_LID_MULTI) scores several tokens per block from the keys
    // already in registers; each token keeps the same per-key add order, so its scores are bit-identical
    for (int i_batch = blockIdx.y; i_batch < n_batch; i_batch += gridDim.y) {
    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
#pragma unroll
            for (int f = 0; f < F4_PER_LANE; ++f) {
                const float4 q_vec = q_shared_f[i_head_inner][f * WARP_SIZE + i_lane];

#pragma unroll
                for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                    ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k][f].x);
                    ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k][f].y);
                    ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k][f].z);
                    ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k][f].w);
                }
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = lightning_indexer_add_mask(dst_shared[tid], lightning_indexer_mask(m_base, i_kv, mrange));
        }
    }
    __syncthreads(); // dst_shared is rewritten by the next token
    }
}

// fork (opt-in GGML_CUDA_LID_ROWS=1, =2 also compares against the one-token-per-block kernel): Flash-Next verify widths
// 1..7 (128/256 dims, 4/16 heads). One block scores KPB keys against every token of the batch: the keys of a warp
// (KPW = 8 at 128d -> 64 keys/block; KPW = 4 at 256d -> 32 keys/block, keeping k_reg <= 32 floats for 0 spills)
// stay in registers, all tokens' queries (chunked by 4 heads) and weights are staged, and the per-key warp reductions
// are replaced by one reduce-scatter per head with the exact xor tree order (16, 8, 4, 2, 1), bit-identical to vec.
#define LID_ROWS_MAXT 8
template <int N_EMBD, int N_HEAD, ggml_type TYPE_K>
static __global__ void __launch_bounds__(256) lightning_indexer_kernel_rows(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_batch, int64_t n_kv, size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3, size_t nbk2, size_t nbk3, size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3, int64_t nem3, int mrange, bool skip_dead, const int32_t * K_rows) {
    constexpr int F4_PER_LANE = N_EMBD / (WARP_SIZE * 4);
    constexpr int KPW         = (N_EMBD == 256) ? 4 : 8; // keys per warp (32 or 64 per block)
    constexpr int KPB         = KPW * 8;
    constexpr int HEAD_CHUNK  = (N_HEAD > 4) ? 4 : N_HEAD;
    constexpr int N_CHUNKS    = N_HEAD / HEAD_CHUNK;
    static_assert(N_EMBD == 128 || N_EMBD == 256, "bad N_EMBD");
    static_assert(N_HEAD % HEAD_CHUNK == 0, "bad N_HEAD");

    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int lane     = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + lane;
    const int64_t start_kv_block = (int64_t) blockIdx.x * KPB;
    const int64_t start_kv       = start_kv_block + i_warp * KPW;

    __shared__ int s_live_mask;
    if (mrange != 0 && skip_dead && i_warp == 0) {
        bool live_t = false;
        if (lane < n_batch) {
            const int * r = (const int *) ((const char *) M + lane*nbm1 + (i_stream % nem3)*nbm3);
            live_t = lightning_indexer_range_overlaps(r, mrange, start_kv_block, start_kv_block + KPB);
        }
        const uint32_t lm = __ballot_sync(0xffffffffu, live_t);
        if (lane == 0) {
            s_live_mask = (int) lm;
        }
    }
    if (mrange && skip_dead) {
        __syncthreads();
        if (s_live_mask == 0) {
            if (tid < KPB) {
                const int64_t i_kv = start_kv_block + tid;
                if (i_kv < n_kv) {
                    for (int t = 0; t < n_batch; ++t) {
                        ((float *) ((char *) dst + t*nb1 + i_stream*nb3))[i_kv] = -INFINITY;
                    }
                }
            }
            return;
        }
    }
    const uint32_t live_mask = (mrange && skip_dead) ? (uint32_t) s_live_mask : ((1u << n_batch) - 1u);

    __shared__ float4 q_s[LID_ROWS_MAXT][HEAD_CHUNK][N_EMBD / 4];
    __shared__ float  w_s[LID_ROWS_MAXT][N_HEAD];

    if (tid < n_batch * N_HEAD) {
        const int t = tid / N_HEAD;
        w_s[t][tid % N_HEAD] = ((const float *) ((const char *) W + t*nbw1 + i_stream*nbw3))[tid % N_HEAD];
    }

    float4 k_reg[KPW][F4_PER_LANE];
    if constexpr (TYPE_K == GGML_TYPE_F32) {
#pragma unroll
        for (int k = 0; k < KPW; ++k) {
            const int64_t i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const int64_t i_row = K_rows != nullptr ? (int64_t) K_rows[i_kv] : i_kv;
                const float4 * k_ptr = (const float4 *) ((const char *) K + i_row*nbk2 + i_stream*nbk3);
#pragma unroll
                for (int f = 0; f < F4_PER_LANE; ++f) {
                    k_reg[k][f] = k_ptr[f * WARP_SIZE + lane];
                }
            } else {
#pragma unroll
                for (int f = 0; f < F4_PER_LANE; ++f) {
                    k_reg[k][f] = make_float4(0, 0, 0, 0);
                }
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < KPW; ++k) {
            const int64_t i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const int64_t i_row = K_rows != nullptr ? (int64_t) K_rows[i_kv] : i_kv;
                const void * k_ptr = (const void *) ((const char *) K + i_row*nbk2 + i_stream*nbk3);
#pragma unroll
                for (int f = 0; f < F4_PER_LANE; ++f) {
                    dequantize_k(k_ptr, &k_reg[k][f], (f * WARP_SIZE + lane) * 4);
                }
            } else {
#pragma unroll
                for (int f = 0; f < F4_PER_LANE; ++f) {
                    k_reg[k][f] = make_float4(0, 0, 0, 0);
                }
            }
        }
    }

    __shared__ float scores_s[N_CHUNKS > 1 ? LID_ROWS_MAXT : 1][N_CHUNKS > 1 ? KPB : 1];
    constexpr int OWNER_MASK = (KPW == 8) ? 3 : 7;
    constexpr int OWNER_SHIFT = (KPW == 8) ? 2 : 3;
    const int kv_slot = i_warp * KPW + (lane >> OWNER_SHIFT);

    for (int hc = 0; hc < N_CHUNKS; ++hc) {
        if (hc > 0) {
            __syncthreads();
        }
        const int h0 = hc * HEAD_CHUNK;
        for (int i = tid; i < n_batch * HEAD_CHUNK * (N_EMBD / 4); i += 256) {
            const int t = i / (HEAD_CHUNK * (N_EMBD / 4));
            if (!((live_mask >> t) & 1u)) {
                continue;
            }
            const int h = (i / (N_EMBD / 4)) % HEAD_CHUNK;
            const int e = i % (N_EMBD / 4);
            q_s[t][h][e] = *(const float4 *) ((const char *) Q + t*nbq2 + (h0 + h)*nbq1 + i_stream*nbq3 + e*sizeof(float4));
        }
        __syncthreads();

        const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
        for (int t = 0; t < n_batch; ++t) {
            if (!((live_mask >> t) & 1u)) {
                if constexpr (N_CHUNKS == 1) {
                    const int64_t i_kv = start_kv + (lane >> OWNER_SHIFT);
                    if ((lane & OWNER_MASK) == 0 && i_kv < n_kv) {
                        ((float *) ((char *) dst + t*nb1 + i_stream*nb3))[i_kv] = -INFINITY;
                    }
                }
                continue;
            }
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                float v[KPW] = { 0.0f };
#pragma unroll
                for (int f = 0; f < F4_PER_LANE; ++f) {
                    const float4 q = q_s[t][h][f * WARP_SIZE + lane];
#pragma unroll
                    for (int k = 0; k < KPW; ++k) {
                        ggml_cuda_mad(v[k], q.x, k_reg[k][f].x);
                        ggml_cuda_mad(v[k], q.y, k_reg[k][f].y);
                        ggml_cuda_mad(v[k], q.z, k_reg[k][f].z);
                        ggml_cuda_mad(v[k], q.w, k_reg[k][f].w);
                    }
                }
                float d;
                if constexpr (KPW == 8) {
                    float a[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) { // offset 16: keep keys 4*b4 + j, send the other four
                        const float recv = __shfl_xor_sync(0xffffffff, b4 ? v[j] : v[j + 4], 16);
                        a[j] = (b4 ? v[j + 4] : v[j]) + recv;
                    }
                    float c[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) { // offset 8
                        const float recv = __shfl_xor_sync(0xffffffff, b3 ? a[j] : a[j + 2], 8);
                        c[j] = (b3 ? a[j + 2] : a[j]) + recv;
                    }
                    d = (b2 ? c[1] : c[0]) + __shfl_xor_sync(0xffffffff, b2 ? c[0] : c[1], 4); // offset 4
                    d += __shfl_xor_sync(0xffffffff, d, 2);
                    d += __shfl_xor_sync(0xffffffff, d, 1);
                } else {
                    float a[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) { // offset 16
                        const float recv = __shfl_xor_sync(0xffffffff, b4 ? v[j] : v[j + 2], 16);
                        a[j] = (b4 ? v[j + 2] : v[j]) + recv;
                    }
                    d = (b3 ? a[1] : a[0]) + __shfl_xor_sync(0xffffffff, b3 ? a[0] : a[1], 8); // offset 8
                    d += __shfl_xor_sync(0xffffffff, d, 4);
                    d += __shfl_xor_sync(0xffffffff, d, 2);
                    d += __shfl_xor_sync(0xffffffff, d, 1);
                }
                d = (d > 0.0f) ? d : 0.0f;
                score += d * w_s[t][h0 + h];
            }
            if constexpr (N_CHUNKS == 1) {
                const int64_t i_kv = start_kv + (lane >> OWNER_SHIFT);
                if ((lane & OWNER_MASK) == 0 && i_kv < n_kv) {
                    const half * m_base = (const half *) ((const char *) M + t*nbm1 + (i_stream % nem3)*nbm3);
                    ((float *) ((char *) dst + t*nb1 + i_stream*nb3))[i_kv] = lightning_indexer_add_mask(score, lightning_indexer_mask(m_base, i_kv, mrange));
                }
            } else if ((lane & OWNER_MASK) == 0) {
                if (hc == 0) {
                    scores_s[t][kv_slot] = score;
                } else {
                    scores_s[t][kv_slot] += score;
                }
            }
        }
    }

    if constexpr (N_CHUNKS > 1) {
        const int64_t i_kv = start_kv + (lane >> OWNER_SHIFT);
        if ((lane & OWNER_MASK) == 0 && i_kv < n_kv) {
            for (int t = 0; t < n_batch; ++t) {
                float out_val = -INFINITY;
                if ((live_mask >> t) & 1u) {
                    const half * m_base = (const half *) ((const char *) M + t*nbm1 + (i_stream % nem3)*nbm3);
                    out_val = lightning_indexer_add_mask(scores_s[t][kv_slot], lightning_indexer_mask(m_base, i_kv, mrange));
                }
                ((float *) ((char *) dst + t*nb1 + i_stream*nb3))[i_kv] = out_val;
            }
        }
    }
}

// [Q4_LID_FAST] High-occupancy streaming F16 lightning-indexer rows kernel (NE=128, NH=4, n_batch <= 4):
// shrinks q_s from 16 KB (MAXT=8) to 8 KB (MAXT=4), keeps K in compact uint2 (half4) registers via
// streaming __ldcs (avoids thrashing the 6 MB L2 with 73 MB/rd of cold pooled K), caches mrange [lo,hi)
// in shared memory, and reproduces lightning_indexer_kernel_rows bit-for-bit (0-ULP).
// Returns: -1 = auto (engage above 65,536 pools, >262K ctx), 0 = off, 1 = force on, 2 = in-op 0-ULP check.
static int q4_lid_fast_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_Q4_LID_FAST");
        if (!e || !*e) {
            return -1;
        }
        auto eq_ci = [](const char * a, const char * b) {
            for (; *a && *b; ++a, ++b) {
                if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) {
                    return false;
                }
            }
            return *a == '\0' && *b == '\0';
        };
        if (eq_ci(e, "auto")) {
            return -1;
        }
        if (eq_ci(e, "0") || eq_ci(e, "off") || eq_ci(e, "false") || eq_ci(e, "no")) {
            return 0;
        }
        return strcmp(e, "2") == 0 ? 2 : 1;
    }();
    return m;
}

static __global__ void __launch_bounds__(256, 4) lightning_indexer_kernel_rows_f16_t4(
        const float * __restrict__ Q, const char * __restrict__ K, const float * __restrict__ W,
        const half * __restrict__ M, float * __restrict__ dst,
        int64_t n_batch, int64_t n_kv, size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3, size_t nbk2, size_t nbk3, size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3, int64_t nem3, int mrange, bool skip_dead, const int32_t * __restrict__ K_rows) {
    constexpr int N_EMBD      = 128;
    constexpr int N_HEAD      = 4;
    constexpr int MAXT        = 4;
    constexpr int KPW         = 8;
    constexpr int KPB         = KPW * 8; // 64 keys/block
    constexpr int OWNER_MASK  = 3;
    constexpr int OWNER_SHIFT = 2;

    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int lane     = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + lane;
    const int64_t start_kv_block = (int64_t) blockIdx.x * KPB;
    const int64_t start_kv       = start_kv_block + i_warp * KPW;

    __shared__ int s_live_mask;
    __shared__ int s_range[MAXT][4];
    if (mrange != 0 && i_warp == 0) {
        bool live_t = false;
        if (lane < n_batch) {
            const int * r = (const int *) ((const char *) M + lane * nbm1 + (i_stream % nem3) * nbm3);
            const int r0 = r[0];
            const int r1 = r[1];
            const int r2 = mrange == 4 ? r[2] : 0;
            const int r3 = mrange == 4 ? r[3] : 0;
            s_range[lane][0] = r0;
            s_range[lane][1] = r1;
            s_range[lane][2] = r2;
            s_range[lane][3] = r3;
            live_t = (r0 < r1 && r0 < start_kv_block + KPB && r1 > start_kv_block) ||
                     (mrange == 4 && r2 < r3 && r2 < start_kv_block + KPB && r3 > start_kv_block);
        }
        const uint32_t lm = __ballot_sync(0xffffffffu, live_t);
        if (lane == 0) {
            s_live_mask = (int) lm;
        }
    }
    if (mrange) {
        __syncthreads();
        if (skip_dead && s_live_mask == 0) {
            if (tid < KPB) {
                const int64_t i_kv = start_kv_block + tid;
                if (i_kv < n_kv) {
                    for (int t = 0; t < n_batch; ++t) {
                        ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv] = -INFINITY;
                    }
                }
            }
            return;
        }
    }
    const uint32_t live_mask = (mrange && skip_dead) ? (uint32_t) s_live_mask : ((1u << n_batch) - 1u);

    __shared__ float4 q_s[MAXT][N_HEAD][N_EMBD / 4]; // 8,192 B (half of stock 16,384 B)
    __shared__ float  w_s[MAXT][N_HEAD];

    if (tid < n_batch * N_HEAD) {
        const int t = tid / N_HEAD;
        const int h = tid % N_HEAD;
        w_s[t][h] = ((const float *) ((const char *) W + t * nbw1 + i_stream * nbw3))[h];
    }
    for (int i = tid; i < n_batch * N_HEAD * (N_EMBD / 4); i += 256) {
        const int t = i / (N_HEAD * (N_EMBD / 4));
        if (!((live_mask >> t) & 1u)) {
            continue;
        }
        const int h = (i / (N_EMBD / 4)) % N_HEAD;
        const int e = i % (N_EMBD / 4);
        q_s[t][h][e] = *(const float4 *) ((const char *) Q + t * nbq2 + h * nbq1 + i_stream * nbq3 + e * sizeof(float4));
    }

    // Stream K rows as compact uint2 (half4) via __ldcs to preserve L2 cache and cut register footprint 2x.
    uint2 k_u2[KPW];
    const char * k_stream_base = K + i_stream * nbk3;
#pragma unroll
    for (int k = 0; k < KPW; ++k) {
        const int64_t i_kv = start_kv + k;
        if (i_kv < n_kv) {
            const int64_t i_row = K_rows != nullptr ? (int64_t) __ldg(K_rows + i_kv) : i_kv;
            const uint2 * k_ptr = (const uint2 *) (k_stream_base + i_row * nbk2);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            k_u2[k] = __ldcs(k_ptr + lane);
#else
            k_u2[k] = k_ptr[lane];
#endif
        } else {
            k_u2[k] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    const int64_t i_kv_out = start_kv + (lane >> OWNER_SHIFT);
    const bool is_owner = ((lane & OWNER_MASK) == 0) && (i_kv_out < n_kv);

    for (int t = 0; t < n_batch; ++t) {
        if (!((live_mask >> t) & 1u)) {
            if (is_owner) {
                ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv_out] = -INFINITY;
            }
            continue;
        }
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < N_HEAD; ++h) {
            const float4 q = q_s[t][h][lane];
            float v[KPW];
#pragma unroll
            for (int k = 0; k < KPW; ++k) {
                half2 h0, h1;
                memcpy(&h0, &k_u2[k].x, sizeof(h0));
                memcpy(&h1, &k_u2[k].y, sizeof(h1));
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                float acc = 0.0f;
                ggml_cuda_mad(acc, q.x, f0.x);
                ggml_cuda_mad(acc, q.y, f0.y);
                ggml_cuda_mad(acc, q.z, f1.x);
                ggml_cuda_mad(acc, q.w, f1.y);
                v[k] = acc;
            }
            float a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float recv = __shfl_xor_sync(0xffffffffu, b4 ? v[j] : v[j + 4], 16);
                a[j] = (b4 ? v[j + 4] : v[j]) + recv;
            }
            float c[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float recv = __shfl_xor_sync(0xffffffffu, b3 ? a[j] : a[j + 2], 8);
                c[j] = (b3 ? a[j + 2] : a[j]) + recv;
            }
            float d = (b2 ? c[1] : c[0]) + __shfl_xor_sync(0xffffffffu, b2 ? c[0] : c[1], 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d = (d > 0.0f) ? d : 0.0f;
            score += d * w_s[t][h];
        }
        if (is_owner) {
            float m_val;
            if (mrange != 0) {
                const bool vis = (i_kv_out >= s_range[t][0] && i_kv_out < s_range[t][1]) ||
                        (mrange == 4 && i_kv_out >= s_range[t][2] && i_kv_out < s_range[t][3]);
                m_val = vis ? 0.0f : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + t * nbm1 + (i_stream % nem3) * nbm3);
                m_val = __half2float(m_base[i_kv_out]);
            }
            ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv_out] = lightning_indexer_add_mask(score, m_val);
        }
    }
}

static __global__ void __launch_bounds__(256) lightning_indexer_rows_f16_check(
        const float * __restrict__ ref_out, const char * __restrict__ act_out,
        const int n_stream, const int n_batch, const int n_kv, const size_t nb1, const size_t nb3) {
    const int64_t total = (int64_t) n_stream * n_batch * n_kv;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int i_kv     = (int) (idx % n_kv);
    const int rem      = (int) (idx / n_kv);
    const int t        = rem % n_batch;
    const int i_stream = rem / n_batch;
    const float a = ref_out[idx];
    const float b = ((const float *) (act_out + t * nb1 + i_stream * nb3))[i_kv];
    if (__float_as_uint(a) != __float_as_uint(b)) {
        printf("Q4_LID_FAST check mismatch: s=%d t=%d kv=%d ref=%08x(%g) act=%08x(%g)\n",
            i_stream, t, i_kv, __float_as_uint(a), a, __float_as_uint(b), b);
        __trap();
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, int mrange
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int DEFAULT_HPP       = (N_EMBD == 256 || N_HEAD >= 16) ? 2 : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;
    constexpr int HEADS_PER_PASS    = N_HEAD < DEFAULT_HPP ? N_HEAD : DEFAULT_HPP;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero
    // A value that does not fit in finite f16 would be stored as inf. The whole tile then
    // rereads K as float, retaining the half round trip for each representable element.

    bool k_big = false;

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                k_big = k_big || lightning_indexer_f16_overflow(v);
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }


    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        bool k_overflow = false;
        if constexpr (TYPE_K != GGML_TYPE_F16) {
            k_overflow = __syncthreads_or(k_big);
        } else {
            __syncthreads();
        }

        // phase 4 - float products of the widened keys for the heads of this pass.
        // F16 keys, and every in-range tile, keep this half round trip so the products do not change by one bit.

        if constexpr (TYPE_K != GGML_TYPE_F16) {
            if (k_overflow) {
#pragma unroll 8
                for (int c = 0; c < N_EMBD_H2; ++c) {
                    float2 k_val[KEYS_PER_THREAD];
#pragma unroll
                    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                        const int row = kl + j*KEY_LANES;
                        const int i_kv = start_kv + row;
                        if (i_kv < n_kv) {
                            const char * k_row = K + i_kv*nbk2 + i_stream*nbk3;
                            if constexpr (TYPE_K == GGML_TYPE_F32) {
                                const float2 v = ((const float2 *) k_row)[c];
                                k_val[j] = make_float2(lightning_indexer_widen_f16(v.x),
                                                      lightning_indexer_widen_f16(v.y));
                            } else {
                                float4 v;
                                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                                dequantize_k(k_row, &v, (c >> 1) * 4);
                                const float2 k = (c & 1) ? make_float2(v.z, v.w) : make_float2(v.x, v.y);
                                k_val[j] = make_float2(lightning_indexer_widen_f16(k.x),
                                                      lightning_indexer_widen_f16(k.y));
                            }
                        } else {
                            k_val[j] = make_float2(0.0f, 0.0f);
                        }
                    }
#pragma unroll
                    for (int h = 0; h < HEADS_PER_PASS; ++h) {
                        const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                            qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                            qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                        }
                    }
                }
            } else {
#pragma unroll 8
                for (int c = 0; c < N_EMBD_H2; ++c) {
                    float2 k_val[KEYS_PER_THREAD];
#pragma unroll
                    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                        k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
                    }
#pragma unroll
                    for (int h = 0; h < HEADS_PER_PASS; ++h) {
                        const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                            qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                            qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                        }
                    }
                }
            }
        } else {
#pragma unroll 8
            for (int c = 0; c < N_EMBD_H2; ++c) {
                float2 k_val[KEYS_PER_THREAD];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
                }
#pragma unroll
                for (int h = 0; h < HEADS_PER_PASS; ++h) {
                    const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                        qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                        qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                    }
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = lightning_indexer_add_mask(score[j], lightning_indexer_mask(m_base, i_kv, mrange));
        }
    }
}

// fork (opt-in GGML_CUDA_LID_EXACT=1): the tile kernel's arithmetic for float32 keys in a register-blocked layout.
// Same numbers bit for bit: representable key elements are rounded to half and widened back, each query-head-key product is
// one fmaf chain over the 128/256 elements in order, and the ReLU-weight sum and mask add are the same expressions.
// A block scores LIX_T tokens x 128 keys (32 tokens at 4 heads, 8 tokens at 16 heads) -> 128 query rows total.
#define LIX_TOKENS 32
#define LIX_KEYS   128
#define LIX_CHUNK  32
#define LIX_LD     (128 + 4)

template <int N_EMBD = 128, int N_HEAD = 4>
static __global__ void __launch_bounds__(256, 2) lightning_indexer_kernel_exact(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_batch, int64_t n_kv, size_t nb1, size_t nb3, size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3, size_t nbw1, size_t nbw3, size_t nbm1, size_t nbm3, int64_t nem3, int mrange,
        bool skip_dead, int swizzle) {
    constexpr int LIX_T = (N_HEAD == 16) ? 8 : 32;
    static_assert(LIX_T * N_HEAD == 128, "query tile must hold 128 rows");

    const int tid = threadIdx.x;
    const int tx  = tid % 16; // keys 4*tx..4*tx+3 and 64+4*tx..64+4*tx+3
    const int ty  = tid / 16; // N_HEAD==4: tokens 2*ty and 2*ty+1; N_HEAD==16: token ty/2, heads 8*(ty&1)..+7

    int kv_tile    = blockIdx.x;
    int batch_tile = blockIdx.y;
    // fork (opt-in GGML_CUDA_LID_SWIZZLE=<G>): blocks run in groups of G key tiles x every token tile, key tile fastest,
    // so a group's keys stay in L2 while the queries stream once per group (default order re-reads every key tile from
    // DRAM once per token tile when the keys exceed L2). Each block computes the same outputs: same bits.
    if (swizzle > 0) {
        const int n_kv_tiles  = gridDim.x;
        const int group_size  = min(swizzle, n_kv_tiles);
        const int64_t n_group = int64_t(group_size) * gridDim.y;
        const int64_t lin     = blockIdx.x + int64_t(blockIdx.y) * gridDim.x;
        const int group       = lin / n_group;
        const int64_t within  = lin % n_group;
        const int g_kv        = min(group_size, n_kv_tiles - group * group_size);
        kv_tile    = group * group_size + within % g_kv;
        batch_tile = within / g_kv;
    }

    const int64_t start_kv    = (int64_t) kv_tile * LIX_KEYS;
    const int64_t start_batch = (int64_t) batch_tile * LIX_T;
    const int     stream      = blockIdx.z;

    // fork (opt-in GGML_CUDA_LID_SKIP_DEAD=1, range masks only): a key tile outside every token's visible range [lo, hi)
    // only ever writes -inf (the mask add returns -inf whatever the score), so it writes that without the products.
    if (skip_dead && mrange != 0) {
        bool live = false;
        if (tid < LIX_T && start_batch + tid < n_batch) {
            const int * r = (const int *) ((const char *) M + (start_batch + tid)*nbm1 + (stream % nem3)*nbm3);
            live = lightning_indexer_range_overlaps(r, mrange, start_kv, start_kv + LIX_KEYS);
        }
        if (!__syncthreads_or(live)) {
            if constexpr (N_HEAD == 4) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int64_t i_batch = start_batch + 2*ty + t;
                    if (i_batch >= n_batch) {
                        continue;
                    }
                    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + stream*nb3);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int64_t i_kv = start_kv + (j < 4 ? 4*tx + j : 64 + 4*tx + j - 4);
                        if (i_kv < n_kv) {
                            dst_base[i_kv] = -INFINITY;
                        }
                    }
                }
            } else {
                const int64_t i_batch = start_batch + (ty >> 1);
                if ((ty & 1) == 0 && i_batch < n_batch) {
                    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + stream*nb3);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int64_t i_kv = start_kv + (j < 4 ? 4*tx + j : 64 + 4*tx + j - 4);
                        if (i_kv < n_kv) {
                            dst_base[i_kv] = -INFINITY;
                        }
                    }
                }
            }
            return;
        }
    }

    // rows of q_s are query rows (token-major, head-minor), rows of k_s are keys; both stored element-major
    __shared__ __align__(16) float q_s[LIX_CHUNK][LIX_LD];
    __shared__ __align__(16) float k_s[LIX_CHUNK][LIX_LD];
    __shared__ float w_s[LIX_T][N_HEAD];

    if (tid < LIX_T * N_HEAD) {
        const int64_t t = start_batch + tid / N_HEAD;
        w_s[tid / N_HEAD][tid % N_HEAD] = t < n_batch ? ((const float *) ((const char *) W + t*nbw1 + stream*nbw3))[tid % N_HEAD] : 0.0f;
    }

    float acc[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[r][j] = 0.0f;
        }
    }

    for (int e0 = 0; e0 < N_EMBD; e0 += LIX_CHUNK) {
        if (e0 > 0) {
            __syncthreads();
        }
        // a warp stages 32 consecutive rows at one 4-element column, so the transposed stores hit distinct banks
#pragma unroll
        for (int it = 0; it < LIX_CHUNK / 8; ++it) {
            const int r  = tid % 128;
            const int c  = 4 * (tid / 128 + 2 * it);
            const int64_t t = start_batch + r / N_HEAD;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < n_batch) {
                qv = *(const float4 *) ((const char *) Q + stream*nbq3 + t*nbq2 + (r % N_HEAD)*nbq1 + (e0 + c)*sizeof(float));
            }
            q_s[c + 0][r] = qv.x;
            q_s[c + 1][r] = qv.y;
            q_s[c + 2][r] = qv.z;
            q_s[c + 3][r] = qv.w;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_kv + r < n_kv) {
                kv = *(const float4 *) (K + stream*nbk3 + (start_kv + r)*nbk2 + (e0 + c)*sizeof(float));
            }
            k_s[c + 0][r] = lightning_indexer_widen_f16(kv.x);
            k_s[c + 1][r] = lightning_indexer_widen_f16(kv.y);
            k_s[c + 2][r] = lightning_indexer_widen_f16(kv.z);
            k_s[c + 3][r] = lightning_indexer_widen_f16(kv.w);
        }
        __syncthreads();

#pragma unroll 4
        for (int e = 0; e < LIX_CHUNK; ++e) {
            const float4 qa = *(const float4 *) &q_s[e][8*ty];
            const float4 qb = *(const float4 *) &q_s[e][8*ty + 4];
            const float4 ka = *(const float4 *) &k_s[e][4*tx];
            const float4 kb = *(const float4 *) &k_s[e][64 + 4*tx];
            const float q[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
            const float k[8] = { ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w };
#pragma unroll
            for (int r = 0; r < 8; ++r) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[r][j] = fmaf(k[j], q[r], acc[r][j]);
                }
            }
        }
    }

    if constexpr (N_HEAD == 4) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int64_t i_batch = start_batch + 2*ty + t;
            if (i_batch >= n_batch) {
                continue;
            }
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (stream % nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + stream*nb3);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int64_t i_kv = start_kv + (j < 4 ? 4*tx + j : 64 + 4*tx + j - 4);
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < N_HEAD; ++h) {
                    score += fmaxf(acc[4*t + h][j], 0.0f) * w_s[2*ty + t][h];
                }
                if (i_kv < n_kv) {
                    dst_base[i_kv] = lightning_indexer_add_mask(score, lightning_indexer_mask(m_base, i_kv, mrange));
                }
            }
        }
    } else {
        const int t_loc = ty >> 1;
        const int h0 = (ty & 1) * 8;
        const int64_t i_batch = start_batch + t_loc;
        const half * m_base = i_batch < n_batch ? (const half *) ((const char *) M + i_batch*nbm1 + (stream % nem3)*nbm3) : nullptr;
        float * dst_base = i_batch < n_batch ? (float *) ((char *) dst + i_batch*nb1 + stream*nb3) : nullptr;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int64_t i_kv = start_kv + (j < 4 ? 4*tx + j : 64 + 4*tx + j - 4);
            float score = 0.0f;
            if (i_batch < n_batch) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    score += fmaxf(acc[r][j], 0.0f) * w_s[t_loc][h0 + r];
                }
            }
            score += __shfl_xor_sync(0xffffffffu, score, 16);
            if ((ty & 1) == 0 && i_batch < n_batch && i_kv < n_kv) {
                dst_base[i_kv] = lightning_indexer_add_mask(score, lightning_indexer_mask(m_base, i_kv, mrange));
            }
        }
    }
}

// fork (opt-in GGML_CUDA_LID_SPLIT16=1): the exact kernel's 32-token x 128-key tile on tensor cores. The keys are
// already f16 values (lightning_indexer_widen_f16), so each query splits into hi = f16(q) and lo = f16(q - hi) and
// q.k = hi.k + lo.k with f16 x f16 products exact in the f32 accumulator: ~22 query mantissa bits, so the scores
// differ from the f32 kernel by accumulation order only (valid math, not the same bits). A block that sees a value
// outside the f16 range computes its tile with f32 scalar dots instead.
#define LIS_LD (32 + 8)

static __device__ __forceinline__ void lightning_indexer_mma_f16(float * c, const uint32_t * a, uint32_t b0, uint32_t b1) {
#if defined(AMPERE_MMA_AVAILABLE)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256, 2) lightning_indexer_kernel_split16(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_batch, int64_t n_kv, size_t nb1, size_t nb3, size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3, size_t nbw1, size_t nbw3, size_t nbm1, size_t nbm3, int64_t nem3, int mrange) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int N_HEAD = 4;
    constexpr int N_EMBD = 128;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int g    = lane / 4;
    const int c    = lane % 4;
    const int wr   = (warp % 4) * 32; // warp rows wr..wr+31 (query rows: token-major, head-minor)
    const int wk   = (warp / 4) * 64; // warp keys wk..wk+63

    const int64_t start_kv    = (int64_t) blockIdx.x * LIX_KEYS;
    const int64_t start_batch = (int64_t) blockIdx.y * LIX_TOKENS;
    const int     stream      = blockIdx.z;

    __shared__ __align__(16) half q_hi[LIX_TOKENS * N_HEAD][LIS_LD];
    __shared__ __align__(16) half q_lo[LIX_TOKENS * N_HEAD][LIS_LD];
    __shared__ __align__(16) half k_s[LIX_KEYS][LIS_LD];
    __shared__ float w_s[LIX_TOKENS][N_HEAD];

    if (tid < LIX_TOKENS * N_HEAD) {
        const int64_t t = start_batch + tid / N_HEAD;
        w_s[tid / N_HEAD][tid % N_HEAD] = t < n_batch ? ((const float *) ((const char *) W + t*nbw1 + stream*nbw3))[tid % N_HEAD] : 0.0f;
    }

    float acc[2][8][4] = {};
    bool overflow = false;

    for (int e0 = 0; e0 < N_EMBD; e0 += 32) {
        if (e0 > 0) {
            __syncthreads();
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + 256*it;
            const int r = i / 8;
            const int e = (i % 8) * 4;
            const int64_t t = start_batch + r / N_HEAD;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < n_batch) {
                qv = *(const float4 *) ((const char *) Q + stream*nbq3 + t*nbq2 + (r % N_HEAD)*nbq1 + (e0 + e)*sizeof(float));
            }
            overflow |= lightning_indexer_f16_overflow(qv);
            const half2 h01 = __float22half2_rn(make_float2(qv.x, qv.y));
            const half2 h23 = __float22half2_rn(make_float2(qv.z, qv.w));
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            *(half2 *) &q_hi[r][e + 0] = h01;
            *(half2 *) &q_hi[r][e + 2] = h23;
            *(half2 *) &q_lo[r][e + 0] = __float22half2_rn(make_float2(qv.x - f01.x, qv.y - f01.y));
            *(half2 *) &q_lo[r][e + 2] = __float22half2_rn(make_float2(qv.z - f23.x, qv.w - f23.y));

            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_kv + r < n_kv) {
                kv = *(const float4 *) (K + stream*nbk3 + (start_kv + r)*nbk2 + (e0 + e)*sizeof(float));
            }
            overflow |= lightning_indexer_f16_overflow(kv);
            *(half2 *) &k_s[r][e + 0] = __float22half2_rn(make_float2(kv.x, kv.y));
            *(half2 *) &k_s[r][e + 2] = __float22half2_rn(make_float2(kv.z, kv.w));
        }
        if (__syncthreads_or(overflow)) {
            overflow = true;
            break;
        }
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t ah[2][4], al[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r0 = wr + 16*m + g;
                ah[m][0] = *(const uint32_t *) &q_hi[r0    ][kk + 2*c];
                ah[m][1] = *(const uint32_t *) &q_hi[r0 + 8][kk + 2*c];
                ah[m][2] = *(const uint32_t *) &q_hi[r0    ][kk + 2*c + 8];
                ah[m][3] = *(const uint32_t *) &q_hi[r0 + 8][kk + 2*c + 8];
                al[m][0] = *(const uint32_t *) &q_lo[r0    ][kk + 2*c];
                al[m][1] = *(const uint32_t *) &q_lo[r0 + 8][kk + 2*c];
                al[m][2] = *(const uint32_t *) &q_lo[r0    ][kk + 2*c + 8];
                al[m][3] = *(const uint32_t *) &q_lo[r0 + 8][kk + 2*c + 8];
            }
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t b0 = *(const uint32_t *) &k_s[wk + 8*n + g][kk + 2*c];
                const uint32_t b1 = *(const uint32_t *) &k_s[wk + 8*n + g][kk + 2*c + 8];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    lightning_indexer_mma_f16(acc[m][n], al[m], b0, b1);
                    lightning_indexer_mma_f16(acc[m][n], ah[m], b0, b1);
                }
            }
        }
    }

    if (overflow) { // block-uniform (set through __syncthreads_or)
        for (int i = tid; i < LIX_TOKENS * LIX_KEYS; i += 256) {
            const int64_t i_batch = start_batch + i / LIX_KEYS;
            const int64_t i_kv    = start_kv + i % LIX_KEYS;
            if (i_batch >= n_batch || i_kv >= n_kv) {
                continue;
            }
            const float * k_row = (const float *) (K + stream*nbk3 + i_kv*nbk2);
            float score = 0.0f;
            for (int h = 0; h < N_HEAD; ++h) {
                const float * q_row = (const float *) ((const char *) Q + stream*nbq3 + i_batch*nbq2 + h*nbq1);
                float dot = 0.0f;
                for (int e = 0; e < N_EMBD; ++e) {
                    dot = fmaf(lightning_indexer_widen_f16(k_row[e]), q_row[e], dot);
                }
                score += fmaxf(dot, 0.0f) * w_s[i / LIX_KEYS][h];
            }
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (stream % nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + stream*nb3);
            dst_base[i_kv] = lightning_indexer_add_mask(score, lightning_indexer_mask(m_base, i_kv, mrange));
        }
        return;
    }

    // accumulator rows g and g+8 of an m tile; head = row % 4 = g % 4 sits in lane bits 2-3
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int row   = wr + 16*m + g + 8*half_row;
            const int t_loc = row / N_HEAD;
            const int64_t i_batch = start_batch + t_loc;
            const float w = w_s[t_loc][row % N_HEAD];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                float s[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = fmaxf(acc[m][n][2*half_row + j], 0.0f) * w;
                    v += __shfl_xor_sync(0xffffffff, v, 4);
                    v += __shfl_xor_sync(0xffffffff, v, 8);
                    s[j] = v;
                }
                if (g % 4 == 0 && i_batch < n_batch) {
                    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (stream % nem3)*nbm3);
                    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + stream*nb3);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int64_t i_kv = start_kv + wk + 8*n + 2*c + j;
                        if (i_kv < n_kv) {
                            dst_base[i_kv] = lightning_indexer_add_mask(s[j], lightning_indexer_mask(m_base, i_kv, mrange));
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// GGML_CUDA_LID_SPLIT16=2: largest |a - b| / (1 + |a|) over outputs finite in both, and outputs whose finiteness differs
// [QSAHOSTROT] WHT-128 rotated pooled keys (LLAMA_QSA_POOL_Q8_ROT, op_params[0] bit 0) store H*k, so q.k = (H*q).(H*k).
// When the Q8_0 TC/DP4A scorers (which rotate q themselves) cannot run, e.g. the pooled-key GET_ROWS was not fused on a
// 2-GPU split, the generic kernels score a copy of q rotated by the same orthonormal Sylvester H_128 instead of aborting.
// The copy keeps q's strides. One warp per 128-float head vector, 4 floats per lane (butterfly as qsa_wht128_warp).
static __global__ void lightning_indexer_rot_q_wht128(const char * __restrict__ q, char * __restrict__ out,
        int64_t n_head, int64_t n_batch, int64_t n_vec, size_t nb1, size_t nb2, size_t nb3) {
    const int     warp = threadIdx.x >> 5;
    const int     lane = threadIdx.x & 31;
    const int64_t v    = (int64_t) blockIdx.x * (blockDim.x >> 5) + warp;
    if (v >= n_vec) {
        return;
    }
    const int64_t h   = v % n_head;
    const int64_t r   = v / n_head;
    const size_t  off = h*nb1 + (r % n_batch)*nb2 + (r / n_batch)*nb3;
    const float * src = (const float *) (q + off) + 4*lane;
    float x0 = src[0], x1 = src[1], x2 = src[2], x3 = src[3];
    const float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
    x0 = a0 + a2; x1 = a1 + a3; x2 = a0 - a2; x3 = a1 - a3;
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool  hi = (lane & m) != 0;
        const float o0 = __shfl_xor_sync(0xffffffffu, x0, m);
        const float o1 = __shfl_xor_sync(0xffffffffu, x1, m);
        const float o2 = __shfl_xor_sync(0xffffffffu, x2, m);
        const float o3 = __shfl_xor_sync(0xffffffffu, x3, m);
        x0 = hi ? (o0 - x0) : (x0 + o0);
        x1 = hi ? (o1 - x1) : (x1 + o1);
        x2 = hi ? (o2 - x2) : (x2 + o2);
        x3 = hi ? (o3 - x3) : (x3 + o3);
    }
    constexpr float inv_sqrt128 = 0.08838834764831844f;
    float * dst = (float *) (out + off) + 4*lane;
    dst[0] = x0*inv_sqrt128; dst[1] = x1*inv_sqrt128; dst[2] = x2*inv_sqrt128; dst[3] = x3*inv_sqrt128;
}

static const float * lightning_indexer_rot_q(ggml_backend_cuda_context & ctx, const ggml_tensor * q,
        ggml_cuda_pool_alloc<char> & buf) {
    GGML_ASSERT(q->ne[0] == 128 && q->nb[0] == sizeof(float));
    const int64_t n_vec = q->ne[1]*q->ne[2]*q->ne[3];
    const size_t  bytes = (q->ne[1] - 1)*q->nb[1] + (q->ne[2] - 1)*q->nb[2] + (q->ne[3] - 1)*q->nb[3] + 128*sizeof(float);
    buf.alloc(bytes);
    constexpr int warps = 4;
    lightning_indexer_rot_q_wht128<<<(unsigned) ((n_vec + warps - 1)/warps), warps*32, 0, ctx.stream()>>>(
            (const char *) q->data, buf.get(), q->ne[1], q->ne[2], n_vec, q->nb[1], q->nb[2], q->nb[3]);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_WARN("[QSAHOSTROT] WHT-128 rotated QSA indexer: Q8_0 TC/DP4A scorer unavailable (n_batch %lld), "
                "scoring with a rotated copy of q on the generic kernels\n", (long long) q->ne[2]);
    }
    return (const float *) buf.get();
}

static __global__ void lightning_indexer_compare_rel(const char * a, const char * b, int64_t n_kv, int64_t n_batch, int64_t n_stream,
        size_t nb1, size_t nb3, unsigned int * max_rel_bits, unsigned long long * n_inf_diff) {
    const int64_t n = n_kv * n_batch * n_stream;
    float mx = 0.0f;
    unsigned long long d = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t kv = i % n_kv, t = i / n_kv % n_batch, s = i / (n_kv * n_batch);
        const size_t off = s*nb3 + t*nb1 + kv*sizeof(float);
        const float x = *(const float *) (a + off), y = *(const float *) (b + off);
        if (isfinite(x) != isfinite(y)) {
            d++;
        } else if (isfinite(x)) {
            mx = fmaxf(mx, fabsf(x - y) / (1.0f + fabsf(x)));
        }
    }
    atomicMax(max_rel_bits, __float_as_uint(mx)); // non-negative floats order like their bits
    if (d) {
        atomicAdd(n_inf_diff, d);
    }
}

// GGML_CUDA_LID_EXACT=2: counts outputs whose bits differ between the exact kernel and the tile kernel
static __global__ void lightning_indexer_compare(const char * a, const char * b, int64_t n_kv, int64_t n_batch, int64_t n_stream,
        size_t nb1, size_t nb3, unsigned long long * n_diff) {
    const int64_t n = n_kv * n_batch * n_stream;
    unsigned long long d = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t kv = i % n_kv, t = i / n_kv % n_batch, s = i / (n_kv * n_batch);
        const size_t off = s*nb3 + t*nb1 + kv*sizeof(float);
        d += *(const uint32_t *) (a + off) != *(const uint32_t *) (b + off);
    }
    if (d) {
        atomicAdd(n_diff, d);
    }
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3, mrange                                                                    \
        );                                                                                  \
    } else

template <int64_t NE, int64_t NH>
static void lightning_indexer_launch_tile(
        ggml_backend_cuda_context & ctx, const ggml_tensor * k,
        const float * q_d, const char * k_d, const float * w_d, const half * m_d, float * dst_d,
        int n_stream, int n_batch, int n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, int mrange) {
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int K_VECS_PER_BLOCK = (NE == 256) ? 32 : 64;
    dim3 block(32, WARPS_PER_BLOCK);
    int num_kv_blocks = (n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK;
    int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
    dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);
    LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, NE, NH, k, GGML_TYPE_F16)
    LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, NE, NH, k, GGML_TYPE_Q4_0)
    LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, NE, NH, k, GGML_TYPE_Q4_1)
    LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, NE, NH, k, GGML_TYPE_Q5_0)
    LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, NE, NH, k, GGML_TYPE_Q5_1)
    LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, NE, NH, k, GGML_TYPE_Q8_0)
    LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, NE, NH, k, GGML_TYPE_BF16)
    LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, NE, NH, k, GGML_TYPE_F32)
    GGML_ABORT("fatal error");
}

template <int NE, int NH>
static void lightning_indexer_launch_rows(
        ggml_backend_cuda_context & ctx, ggml_type tk,
        const float * q_d, const char * kp, const float * w_d, const half * m_d, float * out,
        int n_stream, int n_batch, int n_kv,
        size_t nb1, size_t nb3, size_t nbq1, size_t nbq2, size_t nbq3,
        size_t kstride, size_t kstream, size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3, int64_t nem3, int mrange, bool rows_skip_dead,
        const int32_t * krows) {
    constexpr int kpb = (NE == 256) ? 32 : 64;
    const dim3 rgrid((n_kv + kpb - 1) / kpb, 1, n_stream);
    const dim3 rblock(32, 8);
    if (tk == GGML_TYPE_F32) {
        lightning_indexer_kernel_rows<NE, NH, GGML_TYPE_F32><<<rgrid, rblock, 0, ctx.stream()>>>(
            q_d, kp, w_d, m_d, out, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
            kstride, kstream, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, krows);
    } else if (tk == GGML_TYPE_F16) {
        const int lid_cfg  = q4_lid_fast_mode();
        const int lid_fast = (lid_cfg < 0) ? ((n_kv > 8192) ? 1 : 0) : lid_cfg;
        const bool fast_ok = (NE == 128 && NH == 4 && lid_fast > 0 && n_batch >= 1 && n_batch <= 4 &&
                (((uintptr_t) kp) & 7u) == 0 && (kstride & 7u) == 0 && (kstream & 7u) == 0);
        if constexpr (NE == 128 && NH == 4) {
            if (fast_ok) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_INFO("[Q4_LID_FAST] engaged (mode=%d, n_batch=%d, n_kv=%d, n_stream=%d)\n",
                        lid_fast, n_batch, n_kv, n_stream);
                }
                lightning_indexer_kernel_rows_f16_t4<<<rgrid, rblock, 0, ctx.stream()>>>(
                    q_d, kp, w_d, m_d, out, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
                    kstride, kstream, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, krows);
                CUDA_CHECK(cudaGetLastError());
                if (lid_fast == 2) {
                    const size_t ref_nb1 = (size_t) n_kv * sizeof(float);
                    const size_t ref_nb3 = (size_t) n_batch * ref_nb1;
                    const size_t total   = (size_t) n_stream * n_batch * n_kv;
                    ggml_cuda_pool_alloc<float> ref_buf(ctx.pool(), total);
                    lightning_indexer_kernel_rows<NE, NH, GGML_TYPE_F16><<<rgrid, rblock, 0, ctx.stream()>>>(
                        q_d, kp, w_d, m_d, ref_buf.get(), n_batch, n_kv, ref_nb1, ref_nb3, nbq1, nbq2, nbq3,
                        kstride, kstream, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, krows);
                    lightning_indexer_rows_f16_check<<<(unsigned) ((total + 255) / 256), 256, 0, ctx.stream()>>>(
                        ref_buf.get(), (const char *) out, n_stream, n_batch, n_kv, nb1, nb3);
                    CUDA_CHECK(cudaGetLastError());
                }
                return;
            }
        }
        lightning_indexer_kernel_rows<NE, NH, GGML_TYPE_F16><<<rgrid, rblock, 0, ctx.stream()>>>(
            q_d, kp, w_d, m_d, out, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
            kstride, kstream, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, krows);
    } else if (tk == GGML_TYPE_Q8_0) {
        lightning_indexer_kernel_rows<NE, NH, GGML_TYPE_Q8_0><<<rgrid, rblock, 0, ctx.stream()>>>(
            q_d, kp, w_d, m_d, out, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
            kstride, kstream, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, krows);
    } else if (tk == GGML_TYPE_Q4_0) {
        lightning_indexer_kernel_rows<NE, NH, GGML_TYPE_Q4_0><<<rgrid, rblock, 0, ctx.stream()>>>(
            q_d, kp, w_d, m_d, out, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
            kstride, kstream, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, krows);
    } else {
        lightning_indexer_kernel_rows<NE, NH, GGML_TYPE_BF16><<<rgrid, rblock, 0, ctx.stream()>>>(
            q_d, kp, w_d, m_d, out, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
            kstride, kstream, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, krows);
    }
}

template <int64_t NE, int64_t NH>
static void lightning_indexer_launch_vec(
        ggml_backend_cuda_context & ctx, ggml_type tk,
        const float * q_d, const char * kp, const float * w_d, const half * m_d, float * out,
        int n_stream, int n_batch, int n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t kstride0, size_t kstride, size_t kstream,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, int mrange, const int32_t * krows, const dim3 & grid, const dim3 & block) {
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int K_VECS_PER_BLOCK = (NE == 256) ? 32 : 64;
    switch (tk) {
        case GGML_TYPE_F16:
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, NE, NH, GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
                q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, kstride0, kstride, kstream, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, krows);
            break;
        case GGML_TYPE_Q4_0:
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, NE, NH, GGML_TYPE_Q4_0><<<grid, block, 0, ctx.stream()>>>(
                q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, kstride0, kstride, kstream, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, krows);
            break;
        case GGML_TYPE_Q4_1:
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, NE, NH, GGML_TYPE_Q4_1><<<grid, block, 0, ctx.stream()>>>(
                q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, kstride0, kstride, kstream, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, krows);
            break;
        case GGML_TYPE_Q5_0:
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, NE, NH, GGML_TYPE_Q5_0><<<grid, block, 0, ctx.stream()>>>(
                q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, kstride0, kstride, kstream, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, krows);
            break;
        case GGML_TYPE_Q5_1:
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, NE, NH, GGML_TYPE_Q5_1><<<grid, block, 0, ctx.stream()>>>(
                q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, kstride0, kstride, kstream, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, krows);
            break;
        case GGML_TYPE_Q8_0:
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, NE, NH, GGML_TYPE_Q8_0><<<grid, block, 0, ctx.stream()>>>(
                q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, kstride0, kstride, kstream, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, krows);
            break;
        case GGML_TYPE_BF16:
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, NE, NH, GGML_TYPE_BF16><<<grid, block, 0, ctx.stream()>>>(
                q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, kstride0, kstride, kstream, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, krows);
            break;
        case GGML_TYPE_F32:
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, NE, NH, GGML_TYPE_F32><<<grid, block, 0, ctx.stream()>>>(
                q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, kstride0, kstride, kstream, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, krows);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    // (fork) a range mask, I32 [2, n_tokens] ([lo, hi)) or I32 [4, n_tokens] ([lo0, hi0) U [lo1, hi1))
    const int mrange = m->type == GGML_TYPE_I32 ? (int) m->ne[0] : 0;
    GGML_ASSERT(  m->type == GGML_TYPE_F16 || mrange == 2 || mrange == 4);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const bool      q_rot_req = (dst->op_params[0] & 1) != 0;
    bool            q_rot     = false; // [QSAHOSTROT] q_d holds the rotated copy
    ggml_cuda_pool_alloc<char> q_rot_buf(ctx.pool());
    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // (fork) GGML_CUDA_LI_MMA=1: upstream's mma decode kernel on NVIDIA too (its head-chunk summation order differs)
    static const bool li_mma = [] { const char * e = getenv("GGML_CUDA_LI_MMA"); return e && atoi(e) != 0; }();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (n_embd == 128 && n_head == 64) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (!li_mma && GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            // (fork) our wmma kernel, the NVIDIA default
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK = 8;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (!li_mma && GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            // (fork) our wmma kernel, the NVIDIA default
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK = 8;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if ((n_embd == 128 || n_embd == 256) && (n_head == 4 || n_head == 16) && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        // [Q4P_MU] opt-in direct-gather, range-aware exact multi-user lightning indexer (GGML_CUDA_Q4P_MU=1).
        if (ggml_cuda_q4p_mu_enabled()) {
            ggml_backend_cuda_context::lid_gather_entry * gather_e = nullptr;
            for (auto & e : ctx.lid_gathers) {
                if (e.lid == dst) {
                    gather_e = &e;
                    break;
                }
            }
            if (ggml_cuda_q4p_mu_lightning_indexer_try(ctx, dst, gather_e)) {
                return;
            }
        }
        // fork: keep reduced-precision prefill opt-in until model quality is measured.
        static const bool use_prefill = [] {
            const char * value = getenv("GGML_CUDA_LID_WMMA");
            return value != nullptr && value[0] == '1';
        }();
        if (use_prefill && !q_rot_req && n_embd == 128 && n_head == 4 && n_batch >= 8 && k->type == GGML_TYPE_F32 && GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) {
            const dim3 block(WARP_SIZE, 8);
            const dim3 grid(n_kv / 64 + (n_kv % 64 != 0), n_batch / 8 + (n_batch % 8 != 0), n_stream);
            lightning_indexer_kernel_prefill<<<grid, block, 0, ctx.stream()>>>(
                q_d, (const float *) k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nb3,
                nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange);
            return;
        }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;

        // fork: opt-in register-blocked float32-key path with the tile kernel's exact arithmetic (2 = also check bits)
        static const int exact_mode = [] {
            const char * value = getenv("GGML_CUDA_LID_EXACT");
            return value != nullptr ? atoi(value) : 0;
        }();
        static const bool skip_dead = [] {
            const char * value = getenv("GGML_CUDA_LID_SKIP_DEAD");
            return value != nullptr && value[0] == '1';
        }();
        static const int swizzle = [] {
            const char * value = getenv("GGML_CUDA_LID_SWIZZLE");
            if (value == nullptr) {
                return 0;
            }
            char * end = nullptr;
            const long parsed = strtol(value, &end, 10);
            return end != value && *end == '\0' && parsed > 0
                ? int(std::min(parsed, long(std::numeric_limits<int>::max()))) : 0;
        }();
        static const bool split16_explicit = getenv("GGML_CUDA_LID_SPLIT16") != nullptr;
        static const int split16_mode = [] {
            const char * value = getenv("GGML_CUDA_LID_SPLIT16");
            return value != nullptr ? atoi(value) : 1;
        }();
        // Ampere INT8 Tensor-Core scorer for Q8_0/Q4_0 block-32 keys (d=128, nh=4, n_batch>=8).
        // Checked before exact_mode==1 (F32-only, auto-set in llama-moe-arena) so Q8_0/Q4_0 TC scoring is not bypassed.
        if ((k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) && exact_mode != 2 && ggml_cuda_qsa_prefill_q8_tc_try(ctx, dst)) {
            return;
        }
        if (q_rot_req && !q_rot) {
            q_d = lightning_indexer_rot_q(ctx, q, q_rot_buf);
            q_rot = true;
        }
        // Prefer Wave 2B 64x64 cp.async TC prefill indexer unless user explicitly forced LID_SPLIT16 or
        // diagnostic LID_EXACT=2 bit-compare (llama-moe-arena auto-sets LID_EXACT=1 at model load, which
        // must not silently disable Wave 2B TC QSA prefill on F16 compact pools).
        // The Wave 2B scorer reads the query from dst->src[0]: not usable once the query had to be rotated here.
        if (!(split16_explicit && split16_mode > 0) && exact_mode != 2 && !q_rot && ggml_cuda_qsa_prefill_tc_indexer_try(ctx, dst)) {
            return;
        }
        if (split16_mode > 0 && n_embd == 128 && n_head == 4 && k->type == GGML_TYPE_F32 && GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc)) {
            const dim3 grid_x((n_kv + LIX_KEYS - 1) / LIX_KEYS, (n_batch + LIX_TOKENS - 1) / LIX_TOKENS, n_stream);
            lightning_indexer_kernel_split16<<<grid_x, 256, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
                nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange);
            if (split16_mode == 2) {
                static unsigned long long n_calls = 0;
                ggml_cuda_pool_alloc<char> ref(ctx.pool(), ggml_nbytes(dst));
                lightning_indexer_kernel_exact<128, 4><<<grid_x, 256, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, (float *) ref.get(), n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
                    nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange, false, 0);
                ggml_cuda_pool_alloc<char> stats(ctx.pool(), 16);
                unsigned int * d_rel = (unsigned int *) stats.get();
                unsigned long long * d_inf = (unsigned long long *) (stats.get() + 8);
                CUDA_CHECK(cudaMemsetAsync(stats.get(), 0, 16, ctx.stream()));
                lightning_indexer_compare_rel<<<512, 256, 0, ctx.stream()>>>(ref.get(), (const char *) dst_d, n_kv, n_batch, n_stream, nb1, nb3, d_rel, d_inf);
                char h_stats[16];
                CUDA_CHECK(cudaMemcpyAsync(h_stats, stats.get(), 16, cudaMemcpyDeviceToHost, ctx.stream()));
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                unsigned int rel_bits; unsigned long long n_inf;
                memcpy(&rel_bits, h_stats, 4); memcpy(&n_inf, h_stats + 8, 8);
                float rel; memcpy(&rel, &rel_bits, 4);
                n_calls++;
                if (n_inf != 0 || rel > 1e-5f || (n_calls & (n_calls - 1)) == 0) {
                    ggml_log_internal(n_inf != 0 || rel > 1e-5f ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO,
                        "%s: LID_SPLIT16 check call %llu (n_batch %d n_kv %d): max rel diff %.3e, finiteness diffs %llu\n",
                        __func__, n_calls, (int) n_batch, (int) n_kv, rel, n_inf);
                }
            }
            return;
        }
        if (exact_mode > 0 && k->type == GGML_TYPE_F32 && GGML_CUDA_CC_IS_NVIDIA(cc)) {
            const int lix_tokens = (n_head == 16) ? 8 : 32;
            const dim3 grid_x((n_kv + LIX_KEYS - 1) / LIX_KEYS, (n_batch + lix_tokens - 1) / lix_tokens, n_stream);
            ggml_cuda_pool_alloc<char> ref(ctx.pool());
            if (exact_mode == 2) {
                ref.alloc(ggml_nbytes(dst));
                float * dst_tile = (float *) ref.get();
                if (n_embd == 128 && n_head == 4) {
                    const dim3 block_t(32, WARPS_PER_BLOCK);
                    const dim3 grid_t((n_kv + 63) / 64, (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS, n_stream);
                    lightning_indexer_kernel_tile<WARPS_PER_BLOCK, 64, 128, 4, GGML_TYPE_F32><<<grid_t, block_t, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, dst_tile, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3,
                        nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange);
                } else if (n_embd == 128 && n_head == 16) {
                    const dim3 block_t(32, WARPS_PER_BLOCK);
                    const dim3 grid_t((n_kv + 63) / 64, (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS, n_stream);
                    lightning_indexer_kernel_tile<WARPS_PER_BLOCK, 64, 128, 16, GGML_TYPE_F32><<<grid_t, block_t, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, dst_tile, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3,
                        nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange);
                } else if (n_embd == 256 && n_head == 4) {
                    const dim3 block_t(32, WARPS_PER_BLOCK);
                    const dim3 grid_t((n_kv + 31) / 32, (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS, n_stream);
                    lightning_indexer_kernel_tile<WARPS_PER_BLOCK, 32, 256, 4, GGML_TYPE_F32><<<grid_t, block_t, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, dst_tile, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3,
                        nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange);
                } else {
                    const dim3 block_t(32, WARPS_PER_BLOCK);
                    const dim3 grid_t((n_kv + 31) / 32, (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS, n_stream);
                    lightning_indexer_kernel_tile<WARPS_PER_BLOCK, 32, 256, 16, GGML_TYPE_F32><<<grid_t, block_t, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, dst_tile, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3,
                        nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange);
                }
            }
            if (n_embd == 128 && n_head == 4) {
                lightning_indexer_kernel_exact<128, 4><<<grid_x, 256, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
                    nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange, skip_dead, swizzle);
            } else if (n_embd == 128 && n_head == 16) {
                lightning_indexer_kernel_exact<128, 16><<<grid_x, 256, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
                    nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange, skip_dead, swizzle);
            } else if (n_embd == 256 && n_head == 4) {
                lightning_indexer_kernel_exact<256, 4><<<grid_x, 256, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
                    nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange, skip_dead, swizzle);
            } else {
                lightning_indexer_kernel_exact<256, 16><<<grid_x, 256, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3,
                    nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange, skip_dead, swizzle);
            }
            if (exact_mode == 2) {
                static unsigned long long n_calls = 0, n_diff_total = 0, n_out_total = 0;
                ggml_cuda_pool_alloc<unsigned long long> n_diff(ctx.pool(), 1);
                CUDA_CHECK(cudaMemsetAsync(n_diff.get(), 0, sizeof(unsigned long long), ctx.stream()));
                lightning_indexer_compare<<<512, 256, 0, ctx.stream()>>>(ref.get(), (const char *) dst_d, n_kv, n_batch, n_stream, nb1, nb3, n_diff.get());
                unsigned long long h_diff = 0;
                CUDA_CHECK(cudaMemcpyAsync(&h_diff, n_diff.get(), sizeof(h_diff), cudaMemcpyDeviceToHost, ctx.stream()));
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                n_calls++; n_diff_total += h_diff; n_out_total += (unsigned long long) n_kv * n_batch * n_stream;
                if (h_diff != 0 || (n_calls & (n_calls - 1)) == 0) {
                    ggml_log_internal(h_diff != 0 ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO,
                        "%s: LID_EXACT check call %llu (n_batch %d n_kv %d): %llu differing outputs, total %llu of %llu\n",
                        __func__, n_calls, n_batch, n_kv, h_diff, n_diff_total, n_out_total);
                }
            }
            return;
        }

        if (n_embd == 128 && n_head == 4) {
            lightning_indexer_launch_tile<128, 4>(ctx, k, q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange);
        } else if (n_embd == 128 && n_head == 16) {
            lightning_indexer_launch_tile<128, 16>(ctx, k, q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange);
        } else if (n_embd == 256 && n_head == 4) {
            lightning_indexer_launch_tile<256, 4>(ctx, k, q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange);
        } else {
            lightning_indexer_launch_tile<256, 16>(ctx, k, q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange);
        }
    } else if ((n_embd == 128 || n_embd == 256) && (n_head == 4 || n_head == 16)) {
        // a batch smaller than a token tile, use rows/vec kernel
        constexpr int WARPS_PER_BLOCK = 8;
        const int k_vecs_per_warp = (n_embd == 256) ? 4 : 8;
        const int k_vecs_per_block = k_vecs_per_warp * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + k_vecs_per_block - 1) / k_vecs_per_block;

        ggml_backend_cuda_context::lid_gather_entry * gather_e = nullptr;
        for (auto & e : ctx.lid_gathers) {
            if (e.lid == dst) {
                gather_e = &e;
                break;
            }
        }
        const ggml_type eff_k_type = gather_e != nullptr ? gather_e->cache_type : k->type;

        // fork: GGML_CUDA_LID_MULTI=1 reads each key once for all of the (2-7) verify tokens instead of once per token;
        // =2 also runs the one-token-per-block grid first and counts outputs whose bits differ
        static const int lid_multi = [] {
            const char * value = getenv("GGML_CUDA_LID_MULTI");
            return value != nullptr ? atoi(value) : 0;
        }();
        const bool multi = lid_multi > 0 && n_batch > 1;
        // fork: GGML_CUDA_LID_ROWS scores all (1-7) tokens per block with the reduce-scatter kernel (default on; =0 opts out);
        // =2 also checks the bits
        static const int lid_rows = [] {
            const char * value = getenv("GGML_CUDA_LID_ROWS");
            return value != nullptr ? atoi(value) : 1;
        }();
        static const bool rows_skip_dead = [] {
            const char * value = getenv("GGML_CUDA_LID_ROWS_SKIP_DEAD");
            return value == nullptr || atoi(value) != 0;
        }();
        const bool use_rows = lid_rows > 0 && n_batch <= LID_ROWS_MAXT && n_stream >= 1 &&
            (eff_k_type == GGML_TYPE_F32 || eff_k_type == GGML_TYPE_F16 ||
             eff_k_type == GGML_TYPE_BF16 || eff_k_type == GGML_TYPE_Q8_0 ||
             (GGML_CUDA_CC_IS_NVIDIA(cc) && eff_k_type == GGML_TYPE_Q4_0));
        ggml_cuda_pool_alloc<char> lid_ref(ctx.pool());
        if ((multi && lid_multi == 2) || (use_rows && lid_rows == 2)) {
            if (q_rot_req && !q_rot) {
                // Allocate outer-scope q_rot_buf before inner-scope lid_ref so VMM pool LIFO order holds.
                q_d = lightning_indexer_rot_q(ctx, q, q_rot_buf);
                q_rot = true;
            }
            lid_ref.alloc(ggml_nbytes(dst));
        }
        float * const dst_out = dst_d;

        for (int pass = lid_ref.get() != nullptr ? 0 : 1; pass < 2; ++pass) {
            float * const out = pass == 0 ? (float *) lid_ref.get() : dst_out;
            const dim3 grid(num_kv_blocks, pass == 1 && multi ? 1 : n_batch, n_stream);

            if (pass == 1 && use_rows) {
                const char * kp = gather_e ? gather_e->base : k_d;
                const size_t ks = gather_e ? gather_e->row_stride : nbk2;
                const size_t kz = gather_e ? 0 : nbk3;
                const int32_t * kr = gather_e ? gather_e->rows : nullptr;
                if (gather_e) {
                    GGML_ASSERT(!gather_e->used && n_stream == 1);
                    gather_e->used = true;
                }
                if ((eff_k_type == GGML_TYPE_Q8_0 || eff_k_type == GGML_TYPE_Q4_0) && n_embd == 128 && n_head == 4 && lid_ref.get() == nullptr &&
                        ggml_cuda_qsa_decode_q8_dp4a_try(ctx, dst, eff_k_type, kp, ks, kz, kr, rows_skip_dead)) {
                    continue;
                }
                if (q_rot_req && !q_rot) { q_d = lightning_indexer_rot_q(ctx, q, q_rot_buf); q_rot = true; }
                if (n_embd == 128 && n_head == 4) {
                    lightning_indexer_launch_rows<128, 4>(ctx, eff_k_type, q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, ks, kz, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, kr);
                } else if (n_embd == 128 && n_head == 16) {
                    lightning_indexer_launch_rows<128, 16>(ctx, eff_k_type, q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, ks, kz, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, kr);
                } else if (n_embd == 256 && n_head == 4) {
                    lightning_indexer_launch_rows<256, 4>(ctx, eff_k_type, q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, ks, kz, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, kr);
                } else {
                    lightning_indexer_launch_rows<256, 16>(ctx, eff_k_type, q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, ks, kz, nbw1, nbw3, nbm1, nbm3, nem3, mrange, rows_skip_dead, kr);
                }
                continue;
            }

            // [ROUNDFIX] the GET_ROWS that gathered the pooled keys into src[1] (F16 or Q8_0 rows widened to F32) was skipped
            // by the graph evaluator (ggml_cuda_lid_gather_plan): read the cache rows directly with identical float arithmetic.
            const char * kp = gather_e ? gather_e->base : k_d;
            const size_t ks0 = gather_e ? 0 : nbk1;
            const size_t ks = gather_e ? gather_e->row_stride : nbk2;
            const size_t kz = gather_e ? 0 : nbk3;
            const int32_t * kr = gather_e ? gather_e->rows : nullptr;
            if (gather_e && pass == 1) {
                GGML_ASSERT(!gather_e->used && n_stream == 1);
                gather_e->used = true;
            }
            if (q_rot_req && !q_rot) { q_d = lightning_indexer_rot_q(ctx, q, q_rot_buf); q_rot = true; }
            if (n_embd == 128 && n_head == 4) {
                lightning_indexer_launch_vec<128, 4>(ctx, eff_k_type, q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, ks0, ks, kz, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, kr, grid, block);
            } else if (n_embd == 128 && n_head == 16) {
                lightning_indexer_launch_vec<128, 16>(ctx, eff_k_type, q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, ks0, ks, kz, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, kr, grid, block);
            } else if (n_embd == 256 && n_head == 4) {
                lightning_indexer_launch_vec<256, 4>(ctx, eff_k_type, q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, ks0, ks, kz, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, kr, grid, block);
            } else {
                lightning_indexer_launch_vec<256, 16>(ctx, eff_k_type, q_d, kp, w_d, m_d, out, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, ks0, ks, kz, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, mrange, kr, grid, block);
            }
        }

        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
        // the check needs a host sync, which is illegal while a CUDA graph is being captured; skip it then
        if (lid_ref.get() != nullptr && cap_status == cudaStreamCaptureStatusNone) {
            ggml_cuda_pool_alloc<unsigned long long> n_diff(ctx.pool(), 1);
            CUDA_CHECK(cudaMemsetAsync(n_diff.get(), 0, sizeof(unsigned long long), ctx.stream()));
            lightning_indexer_compare<<<512, 256, 0, ctx.stream()>>>(lid_ref.get(), (const char *) dst_out, n_kv, n_batch, n_stream, nb1, nb3, n_diff.get());
            unsigned long long h_diff = 0;
            CUDA_CHECK(cudaMemcpyAsync(&h_diff, n_diff.get(), sizeof(h_diff), cudaMemcpyDeviceToHost, ctx.stream()));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            static unsigned long long n_calls = 0;
            n_calls++;
            if (h_diff != 0 || (n_calls & (n_calls - 1)) == 0) {
                ggml_log_internal(h_diff != 0 ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO,
                    "%s: LID_MULTI/ROWS check call %llu (n_batch %d n_kv %d): %llu differing outputs\n",
                    __func__, n_calls, n_batch, n_kv, h_diff);
            }
            GGML_ASSERT(h_diff == 0);
        }
        return;
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    if ((dst->op_params[0] & 1) != 0) {
        // WHT-128 rotated pool: the Q8_0 scorers rotate the query natively; every other path gets the rotated
        // query from ggml_cuda_qsa_wht128_rotate_q, so support does not hinge on a later gather fusion
        if (!ggml_cuda_qsa_q8_tc_supports_rot(device, dst) && !ggml_cuda_qsa_wht128_rotate_supported(device, dst)) {
            return false;
        }
    }

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 == 128) {
        if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
            return false;
        }
    } else if (neq0 == 256) {
        if (neq1 != 16 && neq1 != 4) {
            return false;
        }
    } else {
        return false;
    }

    // an F16 mask, or (fork) a range mask I32 [2, n_tokens] or I32 [4, n_tokens]
    if (m->type != GGML_TYPE_F16 && !(m->type == GGML_TYPE_I32 && (nem0 == 2 || nem0 == 4))) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}
