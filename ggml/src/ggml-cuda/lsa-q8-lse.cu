#include "lsa-q8-lse.cuh"

#define LSA_Q8LSE_THREADS 256 // 2 threads per cell (channel blocks 0 / 1)
#define LSA_Q8LSE_ROWS    8   // query rows per pass
#define LSA_Q8LSE_WORDS   17  // u32 words per 68 B row
#define LSA_Q8LSE_QLD     66  // padded query row: halves at 0 and 33 (lanes of a cell pair hit different banks)

template <typename mask_t>
static __global__ void __launch_bounds__(LSA_Q8LSE_THREADS) k_lsa_q8_lse(
        const char * __restrict__ K, const size_t knb1, const float * __restrict__ Q, const int T,
        const char * __restrict__ M, const size_t mnb1, float * __restrict__ out, const int ld_out, const float tau,
        const int32_t * __restrict__ cand, const int32_t * __restrict__ cand_cnt) {
    __shared__ uint32_t s_page[LSA_Q8LSE_CELLS*LSA_Q8LSE_WORDS + 4]; // + pad: the last row's shifted read
    __shared__ float    s_q[LSA_Q8LSE_ROWS*LSA_Q8LSE_QLD];
    __shared__ float    s_red[LSA_Q8LSE_ROWS][LSA_Q8LSE_THREADS/WARP_SIZE];

    int page = blockIdx.x;
    if (cand) {
        if ((int) blockIdx.x >= *cand_cnt) {
            return;
        }
        page = cand[blockIdx.x];
    }
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int wid  = tid / WARP_SIZE;
    const char * base = K + (size_t) page*LSA_Q8LSE_CELLS*knb1;
    if (knb1 == LSA_Q8LSE_WORDS*4 && ((uintptr_t) base) % 16 == 0) {
        const uint4 * src = (const uint4 *) base;
        uint4 * dst4 = (uint4 *) s_page;
        for (int i = tid; i < LSA_Q8LSE_CELLS*LSA_Q8LSE_WORDS/4; i += LSA_Q8LSE_THREADS) {
            dst4[i] = src[i];
        }
    } else {
        for (int i = tid; i < LSA_Q8LSE_CELLS*LSA_Q8LSE_WORDS; i += LSA_Q8LSE_THREADS) {
            const int r = i / LSA_Q8LSE_WORDS;
            s_page[i] = ((const uint32_t *) (base + (size_t) r*knb1))[i - r*LSA_Q8LSE_WORDS];
        }
    }
    if (tid < 4) {
        s_page[LSA_Q8LSE_CELLS*LSA_Q8LSE_WORDS + tid] = 0;
    }
    __syncthreads();

    // cell c, channel block h: bytes [34h, 34h + 34) of the row = fp16 scale + 32 int8; block 1 starts 2 bytes into a word
    const int c = tid >> 1;
    const int h = tid & 1;
    const uint32_t * rw = s_page + c*LSA_Q8LSE_WORDS + (h ? 8 : 0);
    uint32_t v[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        v[i] = h ? __byte_perm(rw[i], rw[i + 1], 0x5432) : rw[i];
    }
    const float scale = __half2float(__ushort_as_half((unsigned short) (v[0] & 0xffffu)));
    float kf[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int j = i + 2; // byte j of the block stream
        kf[i] = (float) (int8_t) ((v[j/4] >> (8*(j%4))) & 0xffu);
    }
    const int cell = page*LSA_Q8LSE_CELLS + c;

    for (int t0 = 0; t0 < T; t0 += LSA_Q8LSE_ROWS) {
        const int nr = min(LSA_Q8LSE_ROWS, T - t0);
        for (int i = tid; i < LSA_Q8LSE_ROWS*LSA_Q8LSE_D; i += LSA_Q8LSE_THREADS) {
            const int r = i / LSA_Q8LSE_D, e = i % LSA_Q8LSE_D;
            s_q[r*LSA_Q8LSE_QLD + (e/32)*33 + e%32] = r < nr ? Q[(size_t) (t0 + r)*LSA_Q8LSE_D + e] : 0.0f;
        }
        __syncthreads();
        float x[LSA_Q8LSE_ROWS];
#pragma unroll
        for (int r = 0; r < LSA_Q8LSE_ROWS; ++r) {
            const float * q = s_q + r*LSA_Q8LSE_QLD + h*33;
            float p = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                p += q[i]*kf[i];
            }
            const float mine  = scale*p;
            const float other = __shfl_xor_sync(0xffffffffu, mine, 1);
            const float dot   = h ? other + mine : mine + other; // block 0 first on both lanes
            float m = 0.0f;
            if (M && r < nr) {
                m = (float) ((const mask_t *) (M + (size_t) (t0 + r)*mnb1))[cell];
            }
            x[r] = h || r >= nr ? -INFINITY : tau*dot + m;
        }
        // page max per row
#pragma unroll
        for (int r = 0; r < LSA_Q8LSE_ROWS; ++r) {
            const float mx = warp_reduce_max(x[r]);
            if (lane == 0) {
                s_red[r][wid] = mx;
            }
        }
        __syncthreads();
        float mx[LSA_Q8LSE_ROWS];
#pragma unroll
        for (int r = 0; r < LSA_Q8LSE_ROWS; ++r) {
            mx[r] = s_red[r][0];
#pragma unroll
            for (int w = 1; w < LSA_Q8LSE_THREADS/WARP_SIZE; ++w) {
                mx[r] = fmaxf(mx[r], s_red[r][w]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < LSA_Q8LSE_ROWS; ++r) {
            const float e = mx[r] == -INFINITY || x[r] == -INFINITY ? 0.0f : expf(x[r] - mx[r]);
            const float s = warp_reduce_sum(e);
            if (lane == 0) {
                s_red[r][wid] = s;
            }
        }
        __syncthreads();
        if (tid < nr) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < LSA_Q8LSE_THREADS/WARP_SIZE; ++w) {
                s += s_red[tid][w];
            }
            float m = -INFINITY;
#pragma unroll
            for (int r = 0; r < LSA_Q8LSE_ROWS; ++r) {
                m = r == tid ? mx[r] : m;
            }
            out[(size_t) (t0 + tid)*ld_out + page] = m == -INFINITY ? -INFINITY : m + logf(s);
        }
        __syncthreads(); // s_q and s_red are rewritten for the next rows
    }
}

bool ggml_cuda_lsa_q8_lse_ok(const ggml_tensor * k, int F) {
    return k->type == GGML_TYPE_Q8_0 && k->ne[0] == LSA_Q8LSE_D && F == LSA_Q8LSE_CELLS && k->nb[1] % 4 == 0 &&
        k->ne[1] % LSA_Q8LSE_CELLS == 0 && k->ne[1]/LSA_Q8LSE_CELLS <= INT32_MAX;
}

void ggml_cuda_lsa_q8_lse(const char * K, size_t knb1, const float * Q, int T, const char * M, size_t mnb1, bool m_f16,
        float * out, int n_pages, int ld_out, float tau, const int32_t * cand, const int32_t * cand_cnt, int max_cand,
        cudaStream_t stream) {
    GGML_ASSERT(knb1 % 4 == 0 && ((uintptr_t) K) % 4 == 0);
    const int grid = cand ? max_cand : n_pages;
    if (grid <= 0 || T <= 0) {
        return;
    }
    if (M && m_f16) {
        k_lsa_q8_lse<half><<<grid, LSA_Q8LSE_THREADS, 0, stream>>>(K, knb1, Q, T, M, mnb1, out, ld_out, tau, cand, cand_cnt);
    } else {
        k_lsa_q8_lse<float><<<grid, LSA_Q8LSE_THREADS, 0, stream>>>(K, knb1, Q, T, M, mnb1, out, ld_out, tau, cand, cand_cnt);
    }
    CUDA_CHECK(cudaGetLastError());
}
