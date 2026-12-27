// Standalone sm_86 parity, CUDA-graph and microbenchmark harness for the routed-expert helpers:
//   1. 4-PRMT and 6-PRMT MXFP4 decodes (swizzled and planar) vs the previous 6-PRMT decode and the kvalues table, all
//      65536 patterns; mxfp4_load_qs8 vs byte loads at all 4 address alignments
//   2. biased-float int -> float conversion over [-49152, 49152] on the device
//   3. vec_dot_mxfp4_q8_1 (sm_80+ path) vs the table-decode version it replaces
//   4. fused [softcap ->] relu^2 -> q8_1 vs the unfused chain (softcap, relu^2, then the stock q8_1 quantizers),
//      SoA (mmid-mxfp4-down) and AoS (mmvq, incl. the IQ4_XS order) layouts; then with the f32 output skipped and
//      masked routes skipped (f32 untouched, live rows identical, masked rows untouched)
//   5. device expert-group compaction vs the host definition
//   6. coalesced grouped matvec vs a per-route kernel in the stock mul_mat_vec_q_moe order (MXFP4, Q4_K, Q8_0),
//      plus a cross-check against mmid-mxfp4-down k_gemv at 2..7 tokens, and up (K=2048) -> down (K=4096) with one
//      route map built for the up and reused by the down
//   7. the producer + compaction + grouped matvec captured in one CUDA graph and replayed with new inputs
//   8. before/after microbenchmarks for the four pillars (skip with --no-bench); every timed pair is also checked
//      for bit-identical outputs:
//      P1 vec_dot_mxfp4_q8_1 GEMV and mmid-mxfp4-down k_gemv_t1 / k_gemv vs the de00bc7d9 kernels (table / 6-PRMT
//         decode, byte loads in vec_dot); lines more than 3% slower than before are tagged SLOWER and counted
//      P2 [softcap ->] relu^2 -> q8_1 alone and in front of the routed down projection: unfused vs fused without f32
//      P3 per-route matvec vs compaction + grouped matvec, up -> down with the route map built twice or reused
//      P4 routed up + down with the shared expert serialized on one stream vs overlapped on a second, eager and graph
// Shapes: up K=768 / K=2048 -> M=4096, down K=4096 M=768, n_ids=10; shared expert K=2688 -> M=3584 and the reverse.
//
// Build:
//   nvcc -std=c++17 -O3 -arch=sm_86 -use_fast_math -DGGML_USE_CUDA -DGGML_CUDA_USE_GRAPHS -Xptxas=-v \
//     -Iggml/include -Iggml/src -Iggml/src/ggml-cuda \
//     tests/test-nano-fused-relu2-mxfp4-cuda.cu -o test-nano-fused-relu2-mxfp4-cuda
// Run: ./test-nano-fused-relu2-mxfp4-cuda [--no-bench] [--n-exp N]   (default N = 128; 512 for the real expert count)

#include "moe-fused-relu2-q8-kernels.cuh"
#include "moe-coalesced-mmvq-kernels.cuh"
#include "mmid-mxfp4-down-kernels.cuh"
#include "test-nano-fused-relu2-mxfp4-legacy.cuh"
#include "mxfp4-ampere.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(err_)); exit(2); } } while (0)

namespace {

int g_fail = 0;
int g_checks = 0;

void expect(bool ok, const char * what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        fprintf(stderr, "FAIL: %s\n", what);
    }
}

uint64_t g_rng = 0x3c6ef372fe94f82bull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 11);
}
float rndf(float lo, float hi) {
    return lo + (hi - lo) * (float) (rnd() & 0xFFFFFF) / 16777216.0f;
}

template <typename T>
T * dev_alloc(size_t n) {
    T * p = nullptr;
    CHECK_CUDA(cudaMalloc((void **) &p, n * sizeof(T) + 256));
    return p;
}

template <typename T>
std::vector<T> to_host(const T * d, size_t n) {
    std::vector<T> h(n);
    CHECK_CUDA(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

__device__ __forceinline__ uint32_t hash32(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
    return (uint32_t) x;
}

// ---------------------------------------------------------------------------------------------------------------------
// 1-3: decode, conversion, vec_dot

__device__ __forceinline__ int2 old_decode_interleaved(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0  = __byte_perm(MMID_MXFP4_DOWN_LUT_W0, MMID_MXFP4_DOWN_LUT_W1, q4);
    const uint32_t h0  = __byte_perm(MMID_MXFP4_DOWN_LUT_W2, MMID_MXFP4_DOWN_LUT_W3, q4);
    const uint32_t l1  = __byte_perm(MMID_MXFP4_DOWN_LUT_W0, MMID_MXFP4_DOWN_LUT_W1, q4 >> 16);
    const uint32_t h1  = __byte_perm(MMID_MXFP4_DOWN_LUT_W2, MMID_MXFP4_DOWN_LUT_W3, q4 >> 16);
    return make_int2((int) __byte_perm(l0, h0, sel), (int) __byte_perm(l1, h1, sel >> 16));
}

__global__ void k_decode_all(int4 * out_new, int4 * out_6p, int4 * out_old) {
    const uint32_t lo = blockIdx.x * blockDim.x + threadIdx.x;
    if (lo >= 65536u) {
        return;
    }
    const uint32_t q4 = lo | (((lo * 40503u + 0x9e37u) & 0xFFFFu) << 16);
    const int2 sw = mxfp4_decode_swizzled_pair(q4);
    const int2 pl = mxfp4_decode_planar_pair(q4);
    const int2 s6 = mxfp4_decode_swizzled_pair_6prmt(q4);
    const int2 p6 = mxfp4_decode_planar_pair_6prmt(q4);
    const int2 os = old_decode_interleaved(q4);
    const int2 ot = get_int_from_table_16((int) q4, kvalues_mxfp4);
    out_new[lo] = make_int4(sw.x, sw.y, pl.x, pl.y);
    out_6p[lo]  = make_int4(s6.x, s6.y, p6.x, p6.y);
    out_old[lo] = make_int4(os.x, os.y, ot.x, ot.y);
}

// mxfp4_load_qs8 at the two qs halves of n consecutive 17-byte blocks (every address alignment) vs byte loads
__global__ void k_load_qs8(const uint8_t * w, uint4 * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * n) {
        return;
    }
    const uint8_t * p = w + (i / 2) * 17 + 1 + 8 * (i % 2);
    const uint2 r = mxfp4_load_qs8(p);
    out[i] = make_uint4(r.x, r.y, (uint32_t) get_int_b1(p, 0), (uint32_t) get_int_b1(p, 1));
}

__global__ void k_zero_i2f(uint32_t * a, uint32_t * b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int s = i - 49152;
    a[i] = __float_as_uint(mxfp4_zero_i2f(MXFP4_ZERO_I2F_BIAS_I32 + s));
    b[i] = __float_as_uint(__int2float_rn(s));
}

__device__ __forceinline__ float old_vec_dot_mxfp4(const void * vbq, const block_q8_1 * bq8_1, const int & kbx, const int & iqs) {
    const block_mxfp4 * bq4 = (const block_mxfp4 *) vbq + kbx;
    const int * q8 = (const int *) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
        const int aux_q4 = get_int_b1(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);
        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
    const float d = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(bq8_1->ds);
    return d * sumi;
}

__global__ void k_vec_dot_pair(const block_mxfp4 * w, const block_q8_1 * y, uint32_t * a, uint32_t * b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    for (int iqs = 0; iqs < 4; iqs += VDR_MXFP4_Q8_1_MMVQ) {
        a[2 * i + iqs / 2] = __float_as_uint(vec_dot_mxfp4_q8_1(w, y + i, i, iqs));
        b[2 * i + iqs / 2] = __float_as_uint(old_vec_dot_mxfp4(w, y + i, i, iqs));
    }
}

__global__ void k_fill_mxfp4(uint8_t * w, int64_t n_blocks, uint64_t seed) {
    for (int64_t b = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; b < n_blocks; b += (int64_t) gridDim.x * blockDim.x) {
        uint8_t * p = w + b * 17;
        p[0] = (uint8_t) (118 + hash32(seed ^ (b * 31)) % 12);
        for (int j = 0; j < 16; ++j) {
            p[1 + j] = (uint8_t) hash32(seed + b * 17 + j);
        }
    }
}

// generic: random bytes, then every half scale of the block set to a small finite value
__global__ void k_fill_generic(uint8_t * w, int64_t n_blocks, int block_bytes, int n_half, uint64_t seed) {
    for (int64_t b = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; b < n_blocks; b += (int64_t) gridDim.x * blockDim.x) {
        uint8_t * p = w + b * block_bytes;
        for (int j = 0; j < block_bytes; ++j) {
            p[j] = (uint8_t) hash32(seed + b * block_bytes + j);
        }
        for (int h = 0; h < n_half; ++h) {
            const float v = 0.001f + (float) (hash32(seed ^ (b * 7 + h)) % 1000) * 1e-5f;
            const half hv = __float2half_rn(v);
            memcpy(p + 2 * h, &hv, 2);
        }
    }
}

void test_decode_and_conversion() {
    int4 * dn = dev_alloc<int4>(65536);
    int4 * d6 = dev_alloc<int4>(65536);
    int4 * dold = dev_alloc<int4>(65536);
    k_decode_all<<<256, 256>>>(dn, d6, dold);
    CHECK_CUDA(cudaGetLastError());
    const auto hn = to_host(dn, 65536);
    const auto h6 = to_host(d6, 65536);
    const auto ho = to_host(dold, 65536);
    int bad_sw = 0, bad_pl = 0, bad_sw6 = 0, bad_pl6 = 0;
    for (int i = 0; i < 65536; ++i) {
        bad_sw  += hn[i].x != ho[i].x || hn[i].y != ho[i].y;
        bad_pl  += hn[i].z != ho[i].z || hn[i].w != ho[i].w;
        bad_sw6 += h6[i].x != ho[i].x || h6[i].y != ho[i].y;
        bad_pl6 += h6[i].z != ho[i].z || h6[i].w != ho[i].w;
    }
    printf("[decode] 65536 patterns vs previous 6-PRMT (swizzled) / kvalues table (planar): 4-PRMT mismatches %d / %d, "
           "6-PRMT mismatches %d / %d\n", bad_sw, bad_pl, bad_sw6, bad_pl6);
    expect(bad_sw == 0 && bad_pl == 0, "device MXFP4 4-PRMT decode");
    expect(bad_sw6 == 0 && bad_pl6 == 0, "device MXFP4 6-PRMT decode");

    {
        const int nblk = 4096;
        uint8_t * w = dev_alloc<uint8_t>((size_t) nblk * 17);
        k_fill_mxfp4<<<64, 256>>>(w, nblk, 0x7777);
        uint4 * lo = dev_alloc<uint4>(2 * nblk);
        k_load_qs8<<<(2 * nblk + 255) / 256, 256>>>(w, lo, nblk);
        CHECK_CUDA(cudaGetLastError());
        const auto hl = to_host(lo, 2 * nblk);
        int bad_ld = 0;
        int seen[4] = { 0, 0, 0, 0 };
        for (int i = 0; i < 2 * nblk; ++i) {
            bad_ld += hl[i].x != hl[i].z || hl[i].y != hl[i].w;
            ++seen[((i / 2) * 17 + 1 + 8 * (i % 2)) & 3];
        }
        printf("[load_qs8] %d loads (alignment 0/1/2/3: %d/%d/%d/%d): mismatches vs byte loads %d\n",
               2 * nblk, seen[0], seen[1], seen[2], seen[3], bad_ld);
        expect(bad_ld == 0 && seen[0] && seen[1] && seen[2] && seen[3], "device mxfp4_load_qs8");
        cudaFree(w); cudaFree(lo);
    }

    const int n = 2 * 49152 + 1;
    uint32_t * a = dev_alloc<uint32_t>(n);
    uint32_t * b = dev_alloc<uint32_t>(n);
    k_zero_i2f<<<(n + 255) / 256, 256>>>(a, b, n);
    CHECK_CUDA(cudaGetLastError());
    const auto ha = to_host(a, n);
    const auto hb = to_host(b, n);
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        bad += ha[i] != hb[i];
    }
    printf("[zero-i2f] %d values in [-49152, 49152]: mismatches %d\n", n, bad);
    expect(bad == 0, "device zero-i2f");

    const int nb = 1 << 16;
    uint8_t * w = dev_alloc<uint8_t>((size_t) nb * 17);
    k_fill_mxfp4<<<256, 256>>>(w, nb, 0x1234);
    std::vector<block_q8_1> hy(nb);
    for (auto & blk : hy) {
        for (int j = 0; j < 32; ++j) {
            blk.qs[j] = (int8_t) (rnd() & 0xFF);
        }
        blk.ds = make_half2(__float2half(rndf(0.001f, 0.05f)), __float2half(0.0f));
    }
    block_q8_1 * dy = dev_alloc<block_q8_1>(nb);
    CHECK_CUDA(cudaMemcpy(dy, hy.data(), nb * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    uint32_t * va = dev_alloc<uint32_t>(2 * nb);
    uint32_t * vb = dev_alloc<uint32_t>(2 * nb);
    k_vec_dot_pair<<<nb / 256, 256>>>((const block_mxfp4 *) w, dy, va, vb, nb);
    CHECK_CUDA(cudaGetLastError());
    const auto hva = to_host(va, 2 * nb);
    const auto hvb = to_host(vb, 2 * nb);
    bad = 0;
    for (int i = 0; i < 2 * nb; ++i) {
        bad += hva[i] != hvb[i];
    }
    printf("[vec_dot_mxfp4_q8_1] %d block dots: mismatches vs table decode %d\n", 2 * nb, bad);
    expect(bad == 0, "vec_dot_mxfp4_q8_1 parity");
    cudaFree(dn); cudaFree(d6); cudaFree(dold); cudaFree(a); cudaFree(b); cudaFree(w); cudaFree(dy); cudaFree(va); cudaFree(vb);
}

// ---------------------------------------------------------------------------------------------------------------------
// 4: fused producer vs the unfused chain

__global__ void k_ref_softcap(const float * x, float * y, float scale, float cap, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = tanhf(scale * x[i]) * cap;
    }
}

__global__ void k_ref_relu_sqr(const float * x, float * y, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) {
        const float r = fmaxf(x[i], 0.0f);
        y[i] = r * r;
    }
}

// quantize_q8_1 with ne2 = ne3 = 1 (quantize.cu), through the same quantize_q8_1_elem
template <bool swizzle_iq4>
static __device__ __forceinline__ void ref_q8_1_elem(const float * x, void * vy, const int64_t i_cont, const int64_t src) {
    block_q8_1 * y = (block_q8_1 *) vy;
    const int64_t ib  = i_cont / QK8_1;
    const int64_t iqs = i_cont % QK8_1;
    const float xi = src >= 0 ? x[src] : 0.0f;
    float amax = fabsf(xi);
    float sum = 0.0f;
    amax = warp_reduce_max<QK8_1>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    if constexpr (swizzle_iq4) {
        y[ib].qs[2*(iqs % 16) + iqs/16] = q;
    } else {
        y[ib].qs[iqs] = q;
    }
    sum = warp_reduce_sum<QK8_1>((float) q);
    if (iqs > 0) {
        return;
    }
    y[ib].ds = make_half2(d, d * sum);
}

template <bool swizzle_iq4>
__global__ void k_ref_quant_aos(const float * x, void * vy, int64_t ne00, int64_t ne0) {
    const int64_t i0 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= ne0) {
        return;
    }
    const int64_t i1 = blockIdx.y;
    ref_q8_1_elem<swizzle_iq4>(x, vy, i1 * ne0 + i0, i0 < ne00 ? i1 * ne00 + i0 : -1);
}

struct relu2_case {
    const char * name;
    int64_t K;
    int64_t rows;
    int layout;
    bool softcap;
    bool routed;   // rows are (token, rank) pairs of n_ids = 10 routes
};

// moe_fused_relu2_q8_launch without its GGML_ABORT (this harness does not link ggml): write_y follows a.y, has_ids a.ids
template <bool softcap, bool write_y, bool has_ids>
void launch_fused_t(const moe_fused_q8_args & a, int layout, const dim3 & grid, cudaStream_t st) {
    const dim3 block(32 * MOE_FUSED_Q8_WARPS);
    if (layout == MOE_FUSED_LAYOUT_SOA) {
        k_moe_fused_relu2_q8<softcap, MOE_FUSED_LAYOUT_SOA, write_y, has_ids><<<grid, block, 0, st>>>(a);
    } else if (layout == MOE_FUSED_LAYOUT_AOS) {
        k_moe_fused_relu2_q8<softcap, MOE_FUSED_LAYOUT_AOS, write_y, has_ids><<<grid, block, 0, st>>>(a);
    } else {
        k_moe_fused_relu2_q8<softcap, MOE_FUSED_LAYOUT_AOS_IQ4, write_y, has_ids><<<grid, block, 0, st>>>(a);
    }
}

template <bool softcap, bool write_y>
void launch_fused_y(const moe_fused_q8_args & a, int layout, const dim3 & grid, cudaStream_t st) {
    a.ids ? launch_fused_t<softcap, write_y, true>(a, layout, grid, st) : launch_fused_t<softcap, write_y, false>(a, layout, grid, st);
}

void launch_fused(const moe_fused_q8_args & a, int layout, bool softcap, int64_t rows, cudaStream_t st) {
    const dim3 grid = moe_fused_relu2_q8_grid(a, rows);
    if (softcap) {
        a.y ? launch_fused_y<true, true>(a, layout, grid, st) : launch_fused_y<true, false>(a, layout, grid, st);
    } else {
        a.y ? launch_fused_y<false, true>(a, layout, grid, st) : launch_fused_y<false, false>(a, layout, grid, st);
    }
}

bool same_bytes(const void * a, const void * b, size_t n) {
    return memcmp(a, b, n) == 0;
}

void run_relu2_case(const relu2_case & c) {
    const int64_t n = c.K * c.rows;
    const int64_t ne0_q = c.layout == MOE_FUSED_LAYOUT_SOA ? c.K : GGML_PAD(c.K, MATRIX_ROW_PADDING);
    const int64_t nb = ne0_q / QK8_1;
    const size_t q_bytes = c.layout == MOE_FUSED_LAYOUT_SOA ? mmid_mxfp4_down_scratch_bytes(c.rows, nb)
                                                           : (size_t) c.rows * nb * sizeof(block_q8_1);
    std::vector<float> hx(n);
    for (auto & v : hx) {
        v = rndf(-3.0f, 3.0f);
    }
    if (n > 64) {
        hx[5] = 0.0f; hx[6] = -0.0f; hx[7] = INFINITY; hx[8] = -INFINITY; hx[9] = NAN;
    }
    // one block of all negatives -> amax 0 after relu
    for (int64_t j = 32; j < 64 && j < n; ++j) {
        hx[j] = -1.0f - (float) j;
    }
    float * x = dev_alloc<float>(n);
    float * t = dev_alloc<float>(n);
    float * y_ref = dev_alloc<float>(n);
    float * y_new = dev_alloc<float>(n);
    char * q_ref = dev_alloc<char>(q_bytes);
    char * q_new = dev_alloc<char>(q_bytes);
    CHECK_CUDA(cudaMemcpy(x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(q_ref, 0x5a, q_bytes));
    CHECK_CUDA(cudaMemset(q_new, 0x5a, q_bytes));

    const float scale = 1.0f / 15.0f;
    const float cap = 15.0f;
    const int threads = 256;
    if (c.softcap) {
        k_ref_softcap<<<(n + threads - 1) / threads, threads>>>(x, t, scale, cap, n);
        k_ref_relu_sqr<<<(n + threads - 1) / threads, threads>>>(t, y_ref, n);
    } else {
        k_ref_relu_sqr<<<(n + threads - 1) / threads, threads>>>(x, y_ref, n);
    }
    if (c.layout == MOE_FUSED_LAYOUT_SOA) {
        const int n_ids = 10;
        std::vector<int32_t> ids(c.rows);
        for (auto & e : ids) {
            e = (int32_t) (rnd() % 64);
        }
        int32_t * dids = dev_alloc<int32_t>(c.rows);
        CHECK_CUDA(cudaMemcpy(dids, ids.data(), c.rows * sizeof(int32_t), cudaMemcpyHostToDevice));
        const dim3 grid((unsigned) ((nb + 7) / 8), (unsigned) c.rows);
        mmid_mxfp4_down::k_quant_q8_1<<<grid, 256>>>(y_ref, dids, (int8_t *) q_ref,
            (half *) (q_ref + mmid_mxfp4_down_q8_d_offset(c.rows, nb)), (int) nb, 64, n_ids, n_ids,
            c.K, c.K * n_ids, n_ids);
        CHECK_CUDA(cudaGetLastError());
        cudaFree(dids);
    } else {
        const dim3 grid((unsigned) ((ne0_q + 255) / 256), (unsigned) c.rows);
        if (c.layout == MOE_FUSED_LAYOUT_AOS_IQ4) {
            k_ref_quant_aos<true><<<grid, 256>>>(y_ref, q_ref, c.K, ne0_q);
        } else {
            k_ref_quant_aos<false><<<grid, 256>>>(y_ref, q_ref, c.K, ne0_q);
        }
    }

    moe_fused_q8_args a = {};
    a.x = x; a.y = y_new; a.q = q_new;
    a.q_d = c.layout == MOE_FUSED_LAYOUT_SOA ? (half *) (q_new + mmid_mxfp4_down_q8_d_offset(c.rows, nb)) : nullptr;
    a.ne0 = c.K; a.ne0_q = ne0_q; a.scale = scale; a.cap = cap;
    launch_fused(a, c.layout, c.softcap, c.rows, 0);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    const auto hy_ref = to_host(y_ref, n);
    const auto hy_new = to_host(y_new, n);
    const auto hq_ref = to_host(q_ref, q_bytes);
    const auto hq_new = to_host(q_new, q_bytes);
    size_t q_cmp = q_bytes;
    if (c.layout == MOE_FUSED_LAYOUT_SOA) {
        // only the qs plane and the d plane carry data; the alignment gap between them is never written
        const size_t qs_b = mmid_mxfp4_down_q8_qs_bytes(c.rows, nb);
        const size_t d_off = mmid_mxfp4_down_q8_d_offset(c.rows, nb);
        const bool ok = same_bytes(hq_ref.data(), hq_new.data(), qs_b) &&
                        same_bytes(hq_ref.data() + d_off, hq_new.data() + d_off, (size_t) c.rows * nb * 2);
        expect(ok, c.name);
        q_cmp = qs_b + (size_t) c.rows * nb * 2;
        printf("[relu2-q8] %-34s f32 %s, q8 %s (%zu bytes)\n", c.name,
               same_bytes(hy_ref.data(), hy_new.data(), n * sizeof(float)) ? "bit-identical" : "DIFFERENT",
               ok ? "bit-identical" : "DIFFERENT", q_cmp);
    } else {
        const bool ok = same_bytes(hq_ref.data(), hq_new.data(), q_bytes);
        expect(ok, c.name);
        printf("[relu2-q8] %-34s f32 %s, q8 %s (%zu bytes)\n", c.name,
               same_bytes(hy_ref.data(), hy_new.data(), n * sizeof(float)) ? "bit-identical" : "DIFFERENT",
               ok ? "bit-identical" : "DIFFERENT", q_cmp);
    }
    expect(same_bytes(hy_ref.data(), hy_new.data(), n * sizeof(float)), c.name);

    // f32 output skipped (the MUL_MAT_ID-only path), and for routed rows ~25% masked routes (-1 or >= n_exp) skipped
    const int n_ids = 10, n_exp = 64;
    std::vector<int32_t> hids(c.rows);
    int n_masked = 0;
    for (auto & e : hids) {
        const uint32_t r = rnd() % 100;
        e = !c.routed || r >= 25 ? (int32_t) (rnd() % n_exp) : (r % 2 ? -1 : n_exp + (int32_t) (r % 3));
        n_masked += e < 0 || e >= n_exp;
    }
    int32_t * dids = dev_alloc<int32_t>(c.rows);
    CHECK_CUDA(cudaMemcpy(dids, hids.data(), c.rows * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(y_new, 0x7f, n * sizeof(float)));
    CHECK_CUDA(cudaMemset(q_new, 0x5a, q_bytes));
    moe_fused_q8_args as = a;
    as.y = nullptr;
    as.ids = c.routed ? dids : nullptr;
    as.n_exp = n_exp; as.n_ids = n_ids; as.ids_stride = n_ids;
    launch_fused(as, c.layout, c.softcap, c.rows, 0);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    const auto hy_skip = to_host(y_new, n);
    const auto hq_skip = to_host(q_new, q_bytes);
    bool y_untouched = true;
    for (int64_t i = 0; i < n && y_untouched; ++i) {
        uint32_t u;
        memcpy(&u, &hy_skip[i], 4);
        y_untouched = u == 0x7f7f7f7fu;
    }
    std::vector<char> fill(nb * sizeof(block_q8_1), 0x5a);
    bool live_ok = true, masked_ok = true;
    for (int64_t r = 0; r < c.rows; ++r) {
        const bool live = !c.routed || (hids[r] >= 0 && hids[r] < n_exp);
        bool same;
        if (c.layout == MOE_FUSED_LAYOUT_SOA) {
            const size_t qs_off = (size_t) r * nb * QK8_1;
            const size_t d_off  = mmid_mxfp4_down_q8_d_offset(c.rows, nb) + (size_t) r * nb * sizeof(half);
            const char * want_qs = live ? hq_ref.data() + qs_off : fill.data();
            const char * want_d  = live ? hq_ref.data() + d_off  : fill.data();
            same = same_bytes(hq_skip.data() + qs_off, want_qs, nb * QK8_1) && same_bytes(hq_skip.data() + d_off, want_d, nb * sizeof(half));
        } else {
            const size_t off = (size_t) r * nb * sizeof(block_q8_1);
            same = same_bytes(hq_skip.data() + off, live ? hq_ref.data() + off : fill.data(), nb * sizeof(block_q8_1));
        }
        (live ? live_ok : masked_ok) &= same;
    }
    printf("[relu2-q8] %-34s f32 skipped: y %s, live rows %s, %d masked rows %s\n", c.name,
           y_untouched ? "untouched" : "WRITTEN", live_ok ? "bit-identical" : "DIFFERENT", n_masked, masked_ok ? "untouched" : "WRITTEN");
    expect(y_untouched && live_ok && masked_ok, c.name);
    cudaFree(dids);
    cudaFree(x); cudaFree(t); cudaFree(y_ref); cudaFree(y_new); cudaFree(q_ref); cudaFree(q_new);
}

void test_relu2_q8() {
    static char names[64][64];
    std::vector<relu2_case> cases;
    int k = 0;
    for (int N : { 1, 8, 16, 32 }) {
        for (bool sc : { false, true }) {
            snprintf(names[k], 64, "down-in K=4096 N=%d SoA%s", N, sc ? " softcap" : "");
            cases.push_back({ names[k++], 4096, 10LL * N, MOE_FUSED_LAYOUT_SOA, sc, true });
            snprintf(names[k], 64, "down-in K=4096 N=%d AoS%s", N, sc ? " softcap" : "");
            cases.push_back({ names[k++], 4096, 10LL * N, MOE_FUSED_LAYOUT_AOS, sc, true });
        }
        snprintf(names[k], 64, "shexp K=3584 N=%d AoS", N);
        cases.push_back({ names[k++], 3584, N, MOE_FUSED_LAYOUT_AOS, false, false });
        snprintf(names[k], 64, "shexp K=2688 N=%d AoS-IQ4 (padded)", N);
        cases.push_back({ names[k++], 2688, N, MOE_FUSED_LAYOUT_AOS_IQ4, false, false });
    }
    for (const auto & c : cases) {
        run_relu2_case(c);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 5-7: compaction and grouped matvec

// stock mul_mat_vec_q_moe shape and order: grid (rows / 2, n_ids), block (32, n_tok), 2 rows per warp
template <ggml_type type>
__global__ void k_ref_moe(const char * vx, const block_q8_1 * vy, const int32_t * ids, float * dst,
                          int ncols_x, int nrows_x, int stride_row_x, int stride_channel_x,
                          int stride_col_y, int stride_channel_y, int nchannels_y,
                          int64_t stride_col_dst, int64_t stride_channel_dst, int ids_stride) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = moe_coal_vdr(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    constexpr moe_coal_vec_dot_t vec_dot = moe_coal_vec_dot(type);

    const int row0 = 2 * blockIdx.x;
    const int channel_dst = blockIdx.y;
    const int token = threadIdx.y;
    const int channel_x = ids[channel_dst + token * ids_stride];
    if (channel_x < 0) {
        if (threadIdx.x < 2 && row0 + (int) threadIdx.x < nrows_x) {
            dst[channel_dst * stride_channel_dst + token * stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const block_q8_1 * y = vy + (channel_dst % nchannels_y) * stride_channel_y + token * stride_col_y;
    const int kbx_offset = channel_x * stride_channel_x + row0 * stride_row_x;
    float tmp0 = 0.0f, tmp1 = 0.0f;
    for (int kbx = threadIdx.x / (qi / vdr); kbx < ncols_x / qk; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
        tmp0 += vec_dot(vx, &y[kby], kbx_offset + kbx, kqs);
        if (row0 + 1 < nrows_x) {
            tmp1 += vec_dot(vx, &y[kby], kbx_offset + stride_row_x + kbx, kqs);
        }
    }
    tmp0 = warp_reduce_sum<WARP_SIZE>(tmp0);
    tmp1 = warp_reduce_sum<WARP_SIZE>(tmp1);
    if (threadIdx.x < 2 && row0 + (int) threadIdx.x < nrows_x) {
        dst[channel_dst * stride_channel_dst + token * stride_col_dst + row0 + threadIdx.x] = threadIdx.x == 0 ? tmp0 : tmp1;
    }
}

struct mm_problem {
    ggml_type type;
    int K, M, n_exp, n_ids, n_tok;
    bool bcast;          // activation shared by every rank (ffn up)
    int mask_pct;
};

struct mm_buffers {
    char * w = nullptr;
    size_t w_cap = 0;
};

size_t type_block_bytes(ggml_type t) {
    switch (t) {
        case GGML_TYPE_MXFP4: return sizeof(block_mxfp4);
        case GGML_TYPE_Q4_K:  return sizeof(block_q4_K);
        case GGML_TYPE_Q8_0:  return sizeof(block_q8_0);
        default: return 0;
    }
}
int type_qk(ggml_type t) {
    return t == GGML_TYPE_Q4_K ? QK_K : 32;
}
const char * type_name(ggml_type t) {
    return t == GGML_TYPE_MXFP4 ? "mxfp4" : t == GGML_TYPE_Q4_K ? "q4_K" : "q8_0";
}

template <ggml_type type>
void launch_ref(const moe_coal_args & a, const int32_t * ids, int n_ids, int n_tok, int stride_channel_x, int ids_stride, cudaStream_t st) {
    const dim3 grid((unsigned) ((a.nrows_x + 1) / 2), (unsigned) n_ids);
    const dim3 block(WARP_SIZE, n_tok);
    k_ref_moe<type><<<grid, block, 0, st>>>(a.vx, a.vy, ids, a.dst, a.ncols_x, a.nrows_x, a.stride_row_x, stride_channel_x,
        a.stride_col_y, a.stride_channel_y, a.nchannels_y, a.stride_col_dst, a.stride_channel_dst, ids_stride);
}

void launch_ref_any(ggml_type t, const moe_coal_args & a, const int32_t * ids, int n_ids, int n_tok, int scx, int ids_stride, cudaStream_t st) {
    switch (t) {
        case GGML_TYPE_MXFP4: launch_ref<GGML_TYPE_MXFP4>(a, ids, n_ids, n_tok, scx, ids_stride, st); break;
        case GGML_TYPE_Q4_K:  launch_ref<GGML_TYPE_Q4_K> (a, ids, n_ids, n_tok, scx, ids_stride, st); break;
        default:              launch_ref<GGML_TYPE_Q8_0> (a, ids, n_ids, n_tok, scx, ids_stride, st); break;
    }
}

void launch_coal_any(ggml_type t, const moe_coal_args & a, int max_groups, cudaStream_t st) {
    switch (t) {
        case GGML_TYPE_MXFP4: moe_coalesced_mmvq_launch<GGML_TYPE_MXFP4>(a, max_groups, st); break;
        case GGML_TYPE_Q4_K:  moe_coalesced_mmvq_launch<GGML_TYPE_Q4_K> (a, max_groups, st); break;
        default:              moe_coalesced_mmvq_launch<GGML_TYPE_Q8_0> (a, max_groups, st); break;
    }
}

void compact_launch(const int32_t * ids, int n_ids, int n_tok, int n_exp, int * hdr, moe_route_group * groups, cudaStream_t st) {
    const int max_groups = n_ids * n_tok;
    switch (moe_compact_threads(max_groups)) {
        case 32:  k_moe_compact_groups<32> <<<1, 32,  0, st>>>(ids, n_ids, n_tok, n_ids, n_exp, hdr, groups, max_groups); break;
        case 64:  k_moe_compact_groups<64> <<<1, 64,  0, st>>>(ids, n_ids, n_tok, n_ids, n_exp, hdr, groups, max_groups); break;
        case 128: k_moe_compact_groups<128><<<1, 128, 0, st>>>(ids, n_ids, n_tok, n_ids, n_exp, hdr, groups, max_groups); break;
        default:  k_moe_compact_groups<256><<<1, 256, 0, st>>>(ids, n_ids, n_tok, n_ids, n_exp, hdr, groups, max_groups); break;
    }
}

std::vector<int32_t> make_ids(int n_ids, int n_tok, int n_exp, int mask_pct) {
    std::vector<int32_t> ids((size_t) n_ids * n_tok);
    for (int t = 0; t < n_tok; ++t) {
        // distinct experts per token, as top-k routing gives; hot experts are shared across tokens
        for (int r = 0; r < n_ids; ++r) {
            int32_t e;
            bool dup;
            do {
                e = (rnd() % 3 == 0) ? (int32_t) (rnd() % std::min(n_exp, 16)) : (int32_t) (rnd() % n_exp);
                dup = false;
                for (int q = 0; q < r; ++q) {
                    dup |= ids[(size_t) t * n_ids + q] == e;
                }
            } while (dup && n_exp > n_ids);
            ids[(size_t) t * n_ids + r] = e;
        }
        for (int r = 0; r < n_ids; ++r) {
            if ((int) (rnd() % 100) < mask_pct) {
                ids[(size_t) t * n_ids + r] = -1;
            }
        }
    }
    return ids;
}

struct mm_run {
    float * dst_ref, * dst_new;
    int32_t * ids;
    char * map;
    block_q8_1 * q8;
    float * x;
    moe_coal_args a;
    int scx;
    size_t dst_n;
};

mm_run setup_problem(const mm_problem & p, mm_buffers & B) {
    mm_run r = {};
    const int qk = type_qk(p.type);
    const size_t bb = type_block_bytes(p.type);
    const int row_blocks = p.K / qk;
    const size_t w_bytes = (size_t) p.n_exp * p.M * row_blocks * bb;
    if (w_bytes > B.w_cap) {
        if (B.w) {
            cudaFree(B.w);
        }
        B.w = dev_alloc<char>(w_bytes);
        B.w_cap = w_bytes;
    }
    const int64_t n_blocks = (int64_t) p.n_exp * p.M * row_blocks;
    if (p.type == GGML_TYPE_MXFP4) {
        k_fill_mxfp4<<<1024, 256>>>((uint8_t *) B.w, n_blocks, 0x5150 + p.K);
    } else if (p.type == GGML_TYPE_Q4_K) {
        k_fill_generic<<<1024, 256>>>((uint8_t *) B.w, n_blocks, (int) bb, 2, 0x7a7a + p.K);
    } else {
        k_fill_generic<<<1024, 256>>>((uint8_t *) B.w, n_blocks, (int) bb, 1, 0x3b3b + p.K);
    }
    CHECK_CUDA(cudaGetLastError());

    const int ne11 = p.bcast ? 1 : p.n_ids;
    const int64_t ne10_padded = GGML_PAD(p.K, MATRIX_ROW_PADDING);
    const int64_t rows = (int64_t) ne11 * p.n_tok;
    std::vector<float> hx((size_t) rows * p.K);
    for (auto & v : hx) {
        v = rndf(-2.0f, 2.0f);
    }
    r.x = dev_alloc<float>(hx.size());
    CHECK_CUDA(cudaMemcpy(r.x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    r.q8 = dev_alloc<block_q8_1>(rows * ne10_padded / QK8_1);
    k_ref_quant_aos<false><<<dim3((unsigned) ((ne10_padded + 255) / 256), (unsigned) rows), 256>>>(r.x, r.q8, p.K, ne10_padded);

    const auto ids = make_ids(p.n_ids, p.n_tok, p.n_exp, p.mask_pct);
    r.ids = dev_alloc<int32_t>(ids.size());
    CHECK_CUDA(cudaMemcpy(r.ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    r.dst_n = (size_t) p.M * p.n_ids * p.n_tok;
    r.dst_ref = dev_alloc<float>(r.dst_n);
    r.dst_new = dev_alloc<float>(r.dst_n);
    CHECK_CUDA(cudaMemset(r.dst_ref, 0xff, r.dst_n * sizeof(float)));
    CHECK_CUDA(cudaMemset(r.dst_new, 0xff, r.dst_n * sizeof(float)));
    r.map = dev_alloc<char>(moe_compact_map_bytes(MOE_COMPACT_MAX_PAIRS));

    moe_coal_args & a = r.a;
    a.vx = B.w;
    a.vy = r.q8;
    a.hdr = (const int *) r.map;
    a.groups = (const moe_route_group *) (r.map + MOE_COMPACT_HDR_BYTES);
    a.dst = r.dst_new;
    a.expert_bytes = (int64_t) p.M * row_blocks * bb;
    a.ncols_x = p.K;
    a.nrows_x = p.M;
    a.stride_row_x = row_blocks;
    a.stride_channel_y = (int) (ne10_padded / QK8_1);
    a.stride_col_y = ne11 * a.stride_channel_y;
    a.nchannels_y = ne11;
    a.stride_col_dst = (int64_t) p.M * p.n_ids;
    a.stride_channel_dst = p.M;
    r.scx = p.M * row_blocks;
    return r;
}

void free_run(mm_run & r) {
    cudaFree(r.dst_ref); cudaFree(r.dst_new); cudaFree(r.ids); cudaFree(r.map); cudaFree(r.q8); cudaFree(r.x);
}

void test_compaction_device() {
    int bad = 0, n = 0;
    int32_t * dids = dev_alloc<int32_t>(MOE_COMPACT_MAX_PAIRS);
    char * map = dev_alloc<char>(moe_compact_map_bytes(MOE_COMPACT_MAX_PAIRS));
    for (int n_tok : { 1, 2, 3, 8, 9, 12, 16, 25 }) {
        for (int n_exp : { 4, 16, 128, 512 }) {
            for (int mask : { 0, 20 }) {
                for (int rep = 0; rep < 20; ++rep) {
                    const int n_ids = 10;
                    const int max_groups = n_ids * n_tok;
                    const auto ids = make_ids(n_ids, n_tok, n_exp, mask);
                    CHECK_CUDA(cudaMemcpy(dids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                    compact_launch(dids, n_ids, n_tok, n_exp, (int *) map, (moe_route_group *) (map + MOE_COMPACT_HDR_BYTES), 0);
                    CHECK_CUDA(cudaGetLastError());
                    const auto hmap = to_host(map, moe_compact_map_bytes(max_groups));
                    std::vector<moe_route_group> ref(max_groups);
                    const int n_ref = moe_compact_reference(ids.data(), n_ids, n_tok, n_ids, n_exp, ref.data(), max_groups);
                    int hdr;
                    memcpy(&hdr, hmap.data(), sizeof(int));
                    const bool ok = hdr == n_ref &&
                        memcmp(hmap.data() + MOE_COMPACT_HDR_BYTES, ref.data(), max_groups * sizeof(moe_route_group)) == 0;
                    bad += !ok;
                    ++n;
                }
            }
        }
    }
    printf("[compact] %d device maps vs host definition: mismatches %d\n", n, bad);
    expect(bad == 0, "device compaction");
    cudaFree(dids);
    cudaFree(map);
}

bool compare_dst(const mm_run & r, const char * what) {
    const auto a = to_host(r.dst_ref, r.dst_n);
    const auto b = to_host(r.dst_new, r.dst_n);
    size_t bad = 0;
    double max_rel = 0.0;
    for (size_t i = 0; i < r.dst_n; ++i) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            ++bad;
            const double d = std::fabs((double) a[i] - (double) b[i]) / std::max(1e-6, std::fabs((double) a[i]));
            max_rel = std::max(max_rel, d);
        }
    }
    printf("[coalesced] %-46s %zu outputs, bit mismatches %zu%s\n", what, r.dst_n, bad, bad ? " (see max rel below)" : "");
    if (bad) {
        printf("            max rel diff %.3g\n", max_rel);
    }
    expect(bad == 0, what);
    return bad == 0;
}

void test_coalesced(int n_exp, mm_buffers & B) {
    std::vector<mm_problem> probs;
    for (int T : { 2, 8, 9, 16 }) {
        probs.push_back({ GGML_TYPE_MXFP4, 4096, 768, n_exp, 10, T, false, T == 9 ? 10 : 0 });
        probs.push_back({ GGML_TYPE_MXFP4, 768, 4096, n_exp, 10, T, true, 0 });
    }
    probs.push_back({ GGML_TYPE_Q4_K, 4096, 768, std::min(n_exp, 64), 10, 12, false, 0 });
    probs.push_back({ GGML_TYPE_Q8_0, 4096, 768, std::min(n_exp, 64), 10, 12, false, 5 });
    probs.push_back({ GGML_TYPE_MXFP4, 4096, 768, 8, 8, 16, false, 0 });   // few experts: full 8-route groups

    for (const auto & p : probs) {
        mm_run r = setup_problem(p, B);
        compact_launch(r.ids, p.n_ids, p.n_tok, p.n_exp, (int *) r.map, (moe_route_group *) (r.map + MOE_COMPACT_HDR_BYTES), 0);
        launch_coal_any(p.type, r.a, p.n_ids * p.n_tok, 0);
        moe_coal_args ar = r.a;
        ar.dst = r.dst_ref;
        launch_ref_any(p.type, ar, r.ids, p.n_ids, p.n_tok, r.scx, p.n_ids, 0);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        char what[128];
        snprintf(what, sizeof(what), "%s K=%d M=%d n_exp=%d T=%d%s%s", type_name(p.type), p.K, p.M, p.n_exp, p.n_tok,
                 p.bcast ? " bcast" : "", p.mask_pct ? " masked" : "");
        compare_dst(r, what);
        free_run(r);
    }

    // cross-check: mmid-mxfp4-down k_gemv (stock-exact at 2..7 tokens) on the same weights and activations
    for (int T = 2; T <= 7; ++T) {
        const mm_problem p = { GGML_TYPE_MXFP4, 4096, 768, n_exp, 10, T, false, 0 };
        mm_run r = setup_problem(p, B);
        const int nb = p.K / 32;
        const int n_routes = p.n_ids * T;
        char * soa = dev_alloc<char>(mmid_mxfp4_down_scratch_bytes(n_routes, nb));
        int8_t * qs = (int8_t *) soa;
        half * qd = (half *) (soa + mmid_mxfp4_down_q8_d_offset(n_routes, nb));
        mmid_mxfp4_down::k_quant_q8_1<<<dim3((nb + 7) / 8, n_routes), 256>>>(r.x, r.ids, qs, qd, nb, p.n_exp, p.n_ids, p.n_ids,
            p.K, (int64_t) p.K * p.n_ids, p.n_ids);
        const dim3 g((p.M + 3) / 4, n_routes);
        const int64_t w_nb2 = r.a.expert_bytes;
        if (T == 2)      mmid_mxfp4_down::k_gemv<2><<<g, 128>>>((const uint8_t *) B.w, qs, qd, r.ids, r.dst_ref, p.M, nb, p.n_exp, p.n_ids, T, p.n_ids, w_nb2, p.M, (int64_t) p.M * p.n_ids, p.n_ids);
        else if (T == 3) mmid_mxfp4_down::k_gemv<3><<<g, 128>>>((const uint8_t *) B.w, qs, qd, r.ids, r.dst_ref, p.M, nb, p.n_exp, p.n_ids, T, p.n_ids, w_nb2, p.M, (int64_t) p.M * p.n_ids, p.n_ids);
        else if (T == 4) mmid_mxfp4_down::k_gemv<4><<<g, 128>>>((const uint8_t *) B.w, qs, qd, r.ids, r.dst_ref, p.M, nb, p.n_exp, p.n_ids, T, p.n_ids, w_nb2, p.M, (int64_t) p.M * p.n_ids, p.n_ids);
        else             mmid_mxfp4_down::k_gemv<6><<<g, 128>>>((const uint8_t *) B.w, qs, qd, r.ids, r.dst_ref, p.M, nb, p.n_exp, p.n_ids, T, p.n_ids, w_nb2, p.M, (int64_t) p.M * p.n_ids, p.n_ids);
        compact_launch(r.ids, p.n_ids, T, p.n_exp, (int *) r.map, (moe_route_group *) (r.map + MOE_COMPACT_HDR_BYTES), 0);
        launch_coal_any(p.type, r.a, n_routes, 0);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        char what[128];
        snprintf(what, sizeof(what), "vs mmid-mxfp4-down k_gemv K=4096 M=768 T=%d", T);
        compare_dst(r, what);
        cudaFree(soa);
        free_run(r);
    }

    // up (K=2048, shared activation) -> down (K=4096): the route map is built once for the up and read again by the down
    mm_buffers Bu;
    for (ggml_type t : { GGML_TYPE_MXFP4, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
        const int ne = t == GGML_TYPE_MXFP4 ? n_exp : std::min(n_exp, 64);
        for (int T : { 2, 8, 16 }) {
            const mm_problem pu = { t, 2048, 4096, ne, 10, T, true, 0 };
            const mm_problem pd = { t, 4096, 768, ne, 10, T, false, T == 8 ? 10 : 0 };
            mm_run ru = setup_problem(pu, Bu);
            mm_run rd = setup_problem(pd, B);
            CHECK_CUDA(cudaMemcpy(ru.ids, rd.ids, (size_t) pd.n_ids * T * sizeof(int32_t), cudaMemcpyDeviceToDevice));
            moe_coal_args au = ru.a;
            au.hdr    = rd.a.hdr;
            au.groups = rd.a.groups;
            compact_launch(rd.ids, pd.n_ids, T, ne, (int *) rd.map, (moe_route_group *) (rd.map + MOE_COMPACT_HDR_BYTES), 0);
            launch_coal_any(t, au, pd.n_ids * T, 0);
            launch_coal_any(t, rd.a, pd.n_ids * T, 0);
            moe_coal_args fu = ru.a, fd = rd.a;
            fu.dst = ru.dst_ref;
            fd.dst = rd.dst_ref;
            launch_ref_any(t, fu, ru.ids, pu.n_ids, T, ru.scx, pu.n_ids, 0);
            launch_ref_any(t, fd, rd.ids, pd.n_ids, T, rd.scx, pd.n_ids, 0);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaDeviceSynchronize());
            char what[128];
            snprintf(what, sizeof(what), "%s up K=2048 M=4096 T=%d (map built)", type_name(t), T);
            compare_dst(ru, what);
            snprintf(what, sizeof(what), "%s down K=4096 M=768 T=%d (map reused)%s", type_name(t), T, pd.mask_pct ? " masked" : "");
            compare_dst(rd, what);
            free_run(ru);
            free_run(rd);
        }
    }
    cudaFree(Bu.w);
}

void test_graph(int n_exp, mm_buffers & B) {
    // relu^2 producer (AoS) -> compaction -> grouped matvec, captured once and replayed with new activations and routes
    const mm_problem p = { GGML_TYPE_MXFP4, 4096, 768, n_exp, 10, 12, false, 0 };
    mm_run r = setup_problem(p, B);
    const int rows = p.n_ids * p.n_tok;
    float * pre = dev_alloc<float>((size_t) rows * p.K);
    moe_fused_q8_args fa = {};
    fa.x = pre; fa.y = r.x; fa.q = r.q8; fa.q_d = nullptr; fa.ne0 = p.K; fa.ne0_q = GGML_PAD(p.K, MATRIX_ROW_PADDING);
    fa.scale = 1.0f; fa.cap = 1.0f;
    const dim3 fgrid = moe_fused_relu2_q8_grid(fa, rows);

    cudaStream_t st;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto enqueue = [&](float * dst) {
        k_moe_fused_relu2_q8<false, MOE_FUSED_LAYOUT_AOS, true, false><<<fgrid, 32 * MOE_FUSED_Q8_WARPS, 0, st>>>(fa);
        compact_launch(r.ids, p.n_ids, p.n_tok, p.n_exp, (int *) r.map, (moe_route_group *) (r.map + MOE_COMPACT_HDR_BYTES), st);
        moe_coal_args a = r.a;
        a.dst = dst;
        moe_coalesced_mmvq_launch<GGML_TYPE_MXFP4>(a, rows, st);
    };
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    enqueue(r.dst_new);
    CHECK_CUDA(cudaStreamEndCapture(st, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));

    int bad_total = 0;
    for (int rep = 0; rep < 3; ++rep) {
        std::vector<float> hp((size_t) rows * p.K);
        for (auto & v : hp) {
            v = rndf(-3.0f, 3.0f);
        }
        const auto ids = make_ids(p.n_ids, p.n_tok, p.n_exp, rep == 2 ? 10 : 0);
        CHECK_CUDA(cudaMemcpyAsync(pre, hp.data(), hp.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(r.ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        enqueue(r.dst_ref);
        CHECK_CUDA(cudaStreamSynchronize(st));
        const auto a = to_host(r.dst_ref, r.dst_n);
        const auto b = to_host(r.dst_new, r.dst_n);
        bad_total += memcmp(a.data(), b.data(), r.dst_n * sizeof(float)) != 0;
    }
    printf("[graph] relu2-q8 + compact + coalesced captured once, 3 replays with new inputs: %s\n", bad_total ? "MISMATCH" : "bit-identical to eager");
    expect(bad_total == 0, "CUDA graph replay");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    cudaFree(pre);
    free_run(r);
}

template <typename F>
float time_us_on(cudaStream_t st, F && f, int iters) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 10; ++i) {
        f();
    }
    cudaEventRecord(a, st);
    for (int i = 0; i < iters; ++i) {
        f();
    }
    cudaEventRecord(b, st);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    CHECK_CUDA(cudaGetLastError());
    return 1000.0f * ms / iters;
}

template <typename F>
float time_us(F && f, int iters) {
    return time_us_on(0, f, iters);
}

// Interleaved ABBA timing (A, B, B, A after shared warmup) to eliminate 300 W boost-clock droop bias.
template <typename FA, typename FB>
void time_abba_us_on(cudaStream_t st, FA && fa, FB && fb, int iters, float & out_a, float & out_b) {
    const int half = std::max(1, iters / 2);
    for (int i = 0; i < 12; ++i) {
        fa();
        fb();
    }
    CHECK_CUDA(cudaStreamSynchronize(st));
    auto measure = [&](auto && fn) -> float {
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        cudaEventRecord(t0, st);
        for (int i = 0; i < half; ++i) {
            fn();
        }
        cudaEventRecord(t1, st);
        cudaEventSynchronize(t1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, t0, t1);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
        CHECK_CUDA(cudaGetLastError());
        return 1000.0f * ms / half;
    };
    const float a1 = measure(fa);
    const float b1 = measure(fb);
    const float b2 = measure(fb);
    const float a2 = measure(fa);
    out_a = 0.5f * (a1 + a2);
    out_b = 0.5f * (b1 + b2);
}

template <typename FA, typename FB>
void time_abba_us(FA && fa, FB && fb, int iters, float & out_a, float & out_b) {
    time_abba_us_on(0, fa, fb, iters, out_a, out_b);
}

float pct_faster(float t_old, float t_new) {
    return t_new > 0.0f ? 100.0f * (t_old / t_new - 1.0f) : 0.0f;
}

// timing is noisy, so a slower "after" is reported and counted, not failed
int g_slower = 0;
const char * perf_tag(float t_old, float t_new) {
    if (t_new > 1.03f * t_old) {
        ++g_slower;
        return "  SLOWER";
    }
    return "";
}

template <typename T>
bool same_dev(const T * a, const T * b, size_t n) {
    const auto ha = to_host(a, n);
    const auto hb = to_host(b, n);
    return memcmp(ha.data(), hb.data(), n * sizeof(T)) == 0;
}

// q8_1 activations (AoS, rows x pad(K)) from random f32
block_q8_1 * make_q8(int64_t K, int64_t rows, float lo, float hi) {
    const int64_t kp = GGML_PAD(K, MATRIX_ROW_PADDING);
    std::vector<float> hx((size_t) (K * rows));
    for (auto & v : hx) {
        v = rndf(lo, hi);
    }
    float * x = dev_alloc<float>(hx.size());
    CHECK_CUDA(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    block_q8_1 * q = dev_alloc<block_q8_1>(rows * kp / QK8_1);
    k_ref_quant_aos<false><<<dim3((unsigned) ((kp + 255) / 256), (unsigned) rows), 256>>>(x, q, K, kp);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaFree(x);
    return q;
}

float * make_f32(int64_t n, float lo, float hi) {
    std::vector<float> h((size_t) n);
    for (auto & v : h) {
        v = rndf(lo, hi);
    }
    float * d = dev_alloc<float>(n);
    CHECK_CUDA(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

uint8_t * make_mxfp4(int64_t n_blocks, uint64_t seed) {
    uint8_t * w = dev_alloc<uint8_t>((size_t) n_blocks * sizeof(block_mxfp4));
    k_fill_mxfp4<<<1024, 256>>>(w, n_blocks, seed);
    CHECK_CUDA(cudaGetLastError());
    return w;
}

// dense MXFP4 GEMV in the mul_mat_vec_q lane split: one warp per row, N activation columns of y_stride blocks
template <bool legacy, int N>
__global__ void __launch_bounds__(128) k_bench_gemv_mxfp4(const void * w, const block_q8_1 * y, float * dst, int M, int nb, int y_stride) {
    constexpr int qi  = QI_MXFP4;
    constexpr int vdr = VDR_MXFP4_Q8_1_MMVQ;
    const int row  = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= M) {
        return;
    }
    float acc[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        acc[j] = 0.0f;
    }
    for (int kbx = lane / (qi / vdr); kbx < nb; kbx += vdr * WARP_SIZE / qi) {
        const int kqs = vdr * (lane % (qi / vdr));
        const int kb  = row * nb + kbx;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const block_q8_1 * yj = y + (int64_t) j * y_stride + kbx;
            acc[j] += legacy ? old_vec_dot_mxfp4(w, yj, kb, kqs) : vec_dot_mxfp4_q8_1(w, yj, kb, kqs);
        }
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        acc[j] = warp_reduce_sum<WARP_SIZE>(acc[j]);
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            dst[(int64_t) j * M + row] = acc[j];
        }
    }
}

template <bool legacy>
void launch_gemv(const void * w, const block_q8_1 * y, float * dst, int M, int nb, int y_stride, int N, cudaStream_t st) {
    const dim3 grid((unsigned) ((M + 3) / 4));
    const dim3 block(WARP_SIZE, 4);
    switch (N) {
        case 1:  k_bench_gemv_mxfp4<legacy, 1> <<<grid, block, 0, st>>>(w, y, dst, M, nb, y_stride); break;
        case 2:  k_bench_gemv_mxfp4<legacy, 2> <<<grid, block, 0, st>>>(w, y, dst, M, nb, y_stride); break;
        case 4:  k_bench_gemv_mxfp4<legacy, 4> <<<grid, block, 0, st>>>(w, y, dst, M, nb, y_stride); break;
        case 8:  k_bench_gemv_mxfp4<legacy, 8> <<<grid, block, 0, st>>>(w, y, dst, M, nb, y_stride); break;
        case 16: k_bench_gemv_mxfp4<legacy, 16><<<grid, block, 0, st>>>(w, y, dst, M, nb, y_stride); break;
        case 32: k_bench_gemv_mxfp4<legacy, 32><<<grid, block, 0, st>>>(w, y, dst, M, nb, y_stride); break;
        default: fprintf(stderr, "launch_gemv: N=%d\n", N); exit(2);
    }
}

// routed down projection on mmid-mxfp4-down: k_gemv_t1 at one token, k_gemv<6> above (as the production dispatch at 5..8)
template <bool legacy>
void launch_down(const uint8_t * w, const int8_t * qs, const half * qd, const int32_t * ids, float * dst,
                 int M, int nb, int n_exp, int n_ids, int T, cudaStream_t st) {
    const int64_t w_nb2 = (int64_t) M * nb * sizeof(block_mxfp4);
    if (T == 1) {
        const dim3 g((unsigned) M, (unsigned) n_ids);
        if (legacy) {
            mmid_legacy::k_gemv_t1<<<g, 128, 0, st>>>(w, qs, qd, ids, dst, M, nb, n_exp, n_ids, n_ids, w_nb2, M);
        } else {
            mmid_mxfp4_down::k_gemv_t1<<<g, 128, 0, st>>>(w, qs, qd, ids, dst, M, nb, n_exp, n_ids, n_ids, w_nb2, M);
        }
    } else {
        const dim3 g((unsigned) ((M + 3) / 4), (unsigned) (n_ids * T));
        if (legacy) {
            mmid_legacy::k_gemv<6><<<g, 128, 0, st>>>(w, qs, qd, ids, dst, M, nb, n_exp, n_ids, T, n_ids, w_nb2, M, (int64_t) M * n_ids, n_ids);
        } else {
            mmid_mxfp4_down::k_gemv<6><<<g, 128, 0, st>>>(w, qs, qd, ids, dst, M, nb, n_exp, n_ids, T, n_ids, w_nb2, M, (int64_t) M * n_ids, n_ids);
        }
    }
}

int32_t * make_dev_ids(int n_ids, int T, int n_exp, int mask_pct) {
    const auto ids = make_ids(n_ids, T, n_exp, mask_pct);
    int32_t * d = dev_alloc<int32_t>(ids.size());
    CHECK_CUDA(cudaMemcpy(d, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    return d;
}

// P1: MXFP4 decode + int -> float conversion
void bench_p1(int n_exp) {
    printf("\n[bench P1] MXFP4 decode, before = de00bc7d9 kernels. vec_dot GEMV: byte loads + kvalues table -> aligned word loads +\n"
           "           6-PRMT; mmid-mxfp4-down: N=1 6-PRMT + I2F -> 4-PRMT + zero-I2F, N=8 unchanged (6-PRMT + I2F on both sides)\n");
    const int K = 4096, M = 768, nb = K / QK8_1, n_ids = 10;
    {
        uint8_t * w = make_mxfp4((int64_t) M * nb, 0x9191);
        block_q8_1 * y = make_q8(K, 8, -2.0f, 2.0f);
        float * d_old = dev_alloc<float>((size_t) 8 * M);
        float * d_new = dev_alloc<float>((size_t) 8 * M);
        for (int N : { 1, 8 }) {
            float t_old = 0.0f, t_new = 0.0f;
            time_abba_us([&] { launch_gemv<true> (w, y, d_old, M, nb, nb, N, 0); },
                         [&] { launch_gemv<false>(w, y, d_new, M, nb, nb, N, 0); }, 200, t_old, t_new);
            const bool same = same_dev(d_old, d_new, (size_t) N * M);
            printf("[bench P1] vec_dot_mxfp4_q8_1 GEMV   K=%d M=%d N=%-2d  before %7.2f us  after %7.2f us  (%+5.1f%%)  outputs %s%s\n",
                   K, M, N, t_old, t_new, pct_faster(t_old, t_new), same ? "bit-identical" : "DIFFERENT", perf_tag(t_old, t_new));
            expect(same, "P1 vec_dot GEMV before/after");
        }
        cudaFree(w); cudaFree(y); cudaFree(d_old); cudaFree(d_new);
    }
    {
        uint8_t * w = make_mxfp4((int64_t) n_exp * M * nb, 0x5150 + K);
        for (int T : { 1, 8 }) {
            const int rows = n_ids * T;
            float * x = make_f32((int64_t) rows * K, 0.0f, 4.0f);
            int32_t * ids = make_dev_ids(n_ids, T, n_exp, 0);
            char * soa = dev_alloc<char>(mmid_mxfp4_down_scratch_bytes(rows, nb));
            int8_t * qs = (int8_t *) soa;
            half * qd = (half *) (soa + mmid_mxfp4_down_q8_d_offset(rows, nb));
            mmid_mxfp4_down::k_quant_q8_1<<<dim3((nb + 7) / 8, rows), 256>>>(x, ids, qs, qd, nb, n_exp, n_ids, n_ids, K, (int64_t) K * n_ids, n_ids);
            float * d_old = dev_alloc<float>((size_t) rows * M);
            float * d_new = dev_alloc<float>((size_t) rows * M);
            float t_old = 0.0f, t_new = 0.0f;
            time_abba_us([&] { launch_down<true> (w, qs, qd, ids, d_old, M, nb, n_exp, n_ids, T, 0); },
                         [&] { launch_down<false>(w, qs, qd, ids, d_new, M, nb, n_exp, n_ids, T, 0); }, 200, t_old, t_new);
            const bool same = same_dev(d_old, d_new, (size_t) rows * M);
            printf("[bench P1] mmid-mxfp4-down %-9s K=%d M=%d N=%-2d  before %7.2f us  after %7.2f us  (%+5.1f%%)  outputs %s%s\n",
                   T == 1 ? "k_gemv_t1" : "k_gemv<6>", K, M, T, t_old, t_new, pct_faster(t_old, t_new), same ? "bit-identical" : "DIFFERENT",
                   perf_tag(t_old, t_new));
            expect(same, "P1 mmid-mxfp4-down before/after");
            cudaFree(x); cudaFree(ids); cudaFree(soa); cudaFree(d_old); cudaFree(d_new);
        }
        cudaFree(w);
    }
}

// P2: fused [softcap ->] relu^2 -> q8_1 with the f32 output skipped
void bench_p2(int n_exp) {
    printf("\n[bench P2] [softcap ->] relu^2 -> q8_1 (SoA): before = softcap / relu^2 / quantize launches with an f32 round trip,\n"
           "           after = one fused launch without the f32 write (routes on a (n_ids, tokens) grid, masked routes skipped)\n");
    const int64_t K = 4096;
    const int64_t nb = K / QK8_1;
    const int n_ids = 10;
    const float scale = 1.0f / 15.0f, cap = 15.0f;
    for (bool sc : { false, true }) {
        for (int N : { 1, 8, 16, 32 }) {
            const int64_t rows = (int64_t) n_ids * N;
            float * x = make_f32(K * rows, -3.0f, 3.0f);
            float * t = dev_alloc<float>(K * rows);
            float * y = dev_alloc<float>(K * rows);
            int32_t * ids = make_dev_ids(n_ids, N, n_exp, 0);
            const size_t qb = mmid_mxfp4_down_scratch_bytes(rows, nb);
            char * q_old = dev_alloc<char>(qb);
            char * q_y   = dev_alloc<char>(qb);
            char * q_new = dev_alloc<char>(qb);
            const size_t d_off = mmid_mxfp4_down_q8_d_offset(rows, nb);
            const int64_t n = K * rows;
            auto unfused = [&] {
                const float * src = x;
                if (sc) {
                    k_ref_softcap<<<(n + 255) / 256, 256>>>(x, t, scale, cap, n);
                    src = t;
                }
                k_ref_relu_sqr<<<(n + 255) / 256, 256>>>(src, y, n);
                mmid_mxfp4_down::k_quant_q8_1<<<dim3((nb + 7) / 8, rows), 256>>>(y, ids, (int8_t *) q_old, (half *) (q_old + d_off),
                    (int) nb, n_exp, n_ids, n_ids, K, K * n_ids, n_ids);
            };
            moe_fused_q8_args a = {};
            a.x = x; a.y = y; a.q = q_y; a.q_d = (half *) (q_y + d_off); a.ne0 = K; a.ne0_q = K; a.scale = scale; a.cap = cap;
            moe_fused_q8_args an = a;
            an.y = nullptr; an.q = q_new; an.q_d = (half *) (q_new + d_off);
            an.ids = ids; an.n_exp = n_exp; an.n_ids = n_ids; an.ids_stride = n_ids;
            const float t_old = time_us(unfused, 200);
            const float t_y   = time_us([&] { launch_fused(a,  MOE_FUSED_LAYOUT_SOA, sc, rows, 0); }, 200);
            const float t_new = time_us([&] { launch_fused(an, MOE_FUSED_LAYOUT_SOA, sc, rows, 0); }, 200);
            const size_t qs_b = mmid_mxfp4_down_q8_qs_bytes(rows, nb);
            const bool same = same_dev(q_old, q_new, qs_b) && same_dev(q_old + d_off, q_new + d_off, (size_t) rows * nb * 2) &&
                              same_dev(q_old, q_y, qs_b);
            printf("[bench P2] act+quant %-7s K=%lld N=%-2d rows=%-3lld  before (%d launches) %7.2f us  fused+f32 %7.2f us  fused %7.2f us  "
                   "(%+5.1f%% vs before, %+5.1f%% vs fused+f32)  q8 %s%s\n",
                   sc ? "softcap" : "plain", (long long) K, N, (long long) rows, sc ? 3 : 2, t_old, t_y, t_new, pct_faster(t_old, t_new),
                   pct_faster(t_y, t_new), same ? "bit-identical" : "DIFFERENT", perf_tag(t_y, t_new));
            expect(same, "P2 act+quant before/after");
            cudaFree(x); cudaFree(t); cudaFree(y); cudaFree(ids); cudaFree(q_old); cudaFree(q_y); cudaFree(q_new);
        }
    }

    // up_out -> [softcap ->] relu^2 -> q8_1 -> down_exps on mmid-mxfp4-down
    const int M = 768;
    uint8_t * w = make_mxfp4((int64_t) n_exp * M * nb, 0x5150 + K);
    for (bool sc : { false, true }) {
        for (int T : { 1, 8 }) {
            const int64_t rows = (int64_t) n_ids * T;
            const int64_t n = K * rows;
            float * x = make_f32(n, -3.0f, 3.0f);
            float * t = dev_alloc<float>(n);
            float * y = dev_alloc<float>(n);
            int32_t * ids = make_dev_ids(n_ids, T, n_exp, 0);
            const size_t d_off = mmid_mxfp4_down_q8_d_offset(rows, nb);
            char * q_old = dev_alloc<char>(mmid_mxfp4_down_scratch_bytes(rows, nb));
            char * q_new = dev_alloc<char>(mmid_mxfp4_down_scratch_bytes(rows, nb));
            float * d_old = dev_alloc<float>((size_t) rows * M);
            float * d_new = dev_alloc<float>((size_t) rows * M);
            auto before = [&] {
                const float * src = x;
                if (sc) {
                    k_ref_softcap<<<(n + 255) / 256, 256>>>(x, t, scale, cap, n);
                    src = t;
                }
                k_ref_relu_sqr<<<(n + 255) / 256, 256>>>(src, y, n);
                mmid_mxfp4_down::k_quant_q8_1<<<dim3((nb + 7) / 8, rows), 256>>>(y, ids, (int8_t *) q_old, (half *) (q_old + d_off),
                    (int) nb, n_exp, n_ids, n_ids, K, K * n_ids, n_ids);
                launch_down<true>(w, (int8_t *) q_old, (half *) (q_old + d_off), ids, d_old, M, (int) nb, n_exp, n_ids, T, 0);
            };
            moe_fused_q8_args a = {};
            a.x = x; a.y = nullptr; a.q = q_new; a.q_d = (half *) (q_new + d_off); a.ids = ids;
            a.ne0 = K; a.ne0_q = K; a.scale = scale; a.cap = cap; a.n_exp = n_exp; a.n_ids = n_ids; a.ids_stride = n_ids;
            auto after = [&] {
                launch_fused(a, MOE_FUSED_LAYOUT_SOA, sc, rows, 0);
                launch_down<false>(w, (int8_t *) q_new, (half *) (q_new + d_off), ids, d_new, M, (int) nb, n_exp, n_ids, T, 0);
            };
            float t_old = 0.0f, t_new = 0.0f;
            time_abba_us(before, after, 200, t_old, t_new);
            const bool same = same_dev(d_old, d_new, (size_t) rows * M);
            printf("[bench P2] up_out -> %-7s relu^2 -> q8_1 -> down K=%lld M=%d N=%-2d  before %7.2f us  after %7.2f us  (%+5.1f%%)  outputs %s\n",
                   sc ? "softcap" : "plain", (long long) K, M, T, t_old, t_new, pct_faster(t_old, t_new), same ? "bit-identical" : "DIFFERENT");
            expect(same, "P2 chain before/after");
            cudaFree(x); cudaFree(t); cudaFree(y); cudaFree(ids); cudaFree(q_old); cudaFree(q_new); cudaFree(d_old); cudaFree(d_new);
        }
    }
    cudaFree(w);
}

// P3: per-route matvec vs compaction + grouped matvec, up -> down sharing one routing
void bench_p3(int n_exp, mm_buffers & B, mm_buffers & B2) {
    printf("\n[bench P3] routed MXFP4 matvec: before = per-route kernel (stock mul_mat_vec_q_moe shape/order), after = compact + grouped\n"
           "           ggml_cuda_mul_mat_id runs grouped in place of the per-route MMVQ up to get_mmvq_mmid_max_batch tokens (7 for\n"
           "           MXFP4) and only for K >= 1024; above that MMQ runs, which this harness does not time\n");
    for (int T : { 2, 8, 9, 16 }) {
        const mm_problem pd = { GGML_TYPE_MXFP4, 4096, 768, n_exp, 10, T, false, 0 };
        mm_run rd = setup_problem(pd, B);
        const int max_groups = pd.n_ids * T;
        moe_coal_args fd = rd.a;
        fd.dst = rd.dst_ref;
        auto compact = [&] { compact_launch(rd.ids, pd.n_ids, T, n_exp, (int *) rd.map, (moe_route_group *) (rd.map + MOE_COMPACT_HDR_BYTES), 0); };
        compact();
        float t_rd = 0.0f, t_cd = 0.0f;
        time_abba_us([&] { launch_ref_any(pd.type, fd, rd.ids, pd.n_ids, T, rd.scx, pd.n_ids, 0); },
                     [&] { launch_coal_any(pd.type, rd.a, max_groups, 0); }, 200, t_rd, t_cd);
        const float t_cmp = time_us(compact, 200);
        int n_groups = 0;
        CHECK_CUDA(cudaMemcpy(&n_groups, rd.map, sizeof(int), cudaMemcpyDeviceToHost));
        const bool same_d = same_dev(rd.dst_ref, rd.dst_new, rd.dst_n);
        printf("[bench P3] T=%-2d groups=%-3d down K=4096 M=768   per-route %7.2f us  grouped %7.2f us  (%+5.1f%%)  compact %5.2f us  outputs %s\n",
               T, n_groups, t_rd, t_cd, pct_faster(t_rd, t_cd), t_cmp, same_d ? "bit-identical" : "DIFFERENT");
        expect(same_d, "P3 per-route vs grouped (down)");

        for (int Ku : { 768, 2048 }) {
            const mm_problem pu = { GGML_TYPE_MXFP4, Ku, 4096, n_exp, 10, T, true, 0 };
            mm_run ru = setup_problem(pu, B2);
            CHECK_CUDA(cudaMemcpy(ru.ids, rd.ids, (size_t) pd.n_ids * T * sizeof(int32_t), cudaMemcpyDeviceToDevice));
            moe_coal_args cu = ru.a;
            cu.hdr    = rd.a.hdr;
            cu.groups = rd.a.groups;
            moe_coal_args fu = ru.a;
            fu.dst = ru.dst_ref;
            float t_ru = 0.0f, t_cu = 0.0f;
            time_abba_us([&] { launch_ref_any(pu.type, fu, ru.ids, pu.n_ids, T, ru.scx, pu.n_ids, 0); },
                         [&] { launch_coal_any(pu.type, cu, max_groups, 0); }, 200, t_ru, t_cu);
            float t_ref_pair = 0.0f, t_reuse_pair = 0.0f;
            time_abba_us([&] {
                launch_ref_any(pu.type, fu, ru.ids, pu.n_ids, T, ru.scx, pu.n_ids, 0);
                launch_ref_any(pd.type, fd, rd.ids, pd.n_ids, T, rd.scx, pd.n_ids, 0);
            }, [&] {
                compact(); launch_coal_any(pu.type, cu, max_groups, 0);
                launch_coal_any(pd.type, rd.a, max_groups, 0);
            }, 200, t_ref_pair, t_reuse_pair);
            const float t_cold_pair = time_us([&] {
                compact(); launch_coal_any(pu.type, cu, max_groups, 0);
                compact(); launch_coal_any(pd.type, rd.a, max_groups, 0);
            }, 200);
            const bool same = same_dev(ru.dst_ref, ru.dst_new, ru.dst_n) && same_dev(rd.dst_ref, rd.dst_new, rd.dst_n);
            printf("[bench P3] T=%-2d groups=%-3d up   K=%-4d M=4096  per-route %7.2f us  grouped %7.2f us  (%+5.1f%%)%s\n",
                   T, n_groups, Ku, t_ru, t_cu, pct_faster(t_ru, t_cu), Ku < 1024 ? "  (declined by the dispatch: K < 1024)" : "");
            printf("[bench P3] T=%-2d up K=%-4d -> down: per-route %7.2f us  compact x2 + grouped %7.2f us (%+5.1f%%)  compact once (map reused) %7.2f us (%+5.1f%%)  outputs %s\n",
                   T, Ku, t_ref_pair, t_cold_pair, pct_faster(t_ref_pair, t_cold_pair), t_reuse_pair, pct_faster(t_ref_pair, t_reuse_pair),
                   same ? "bit-identical" : "DIFFERENT");
            expect(same, "P3 per-route vs grouped (up -> down)");
            free_run(ru);
        }
        free_run(rd);
    }
}

// P4: shared expert overlapped with the routed experts on a second stream
void bench_p4(int n_exp) {
    printf("\n[bench P4] routed up -> relu^2 -> q8_1 -> down (MXFP4, n_ids=10) + shared expert up -> relu^2 -> q8_1 -> down (MXFP4):\n"
           "           before = shared expert serialized on stream 0, after = on stream 1 (event fork / join)\n");
    const int n_ids = 10, Ku = 768, Mu = 4096, Ks = 2688, Ms = 3584;
    const int nbu = Ku / QK8_1, nbd = Mu / QK8_1, nbs_u = Ks / QK8_1, nbs_d = Ms / QK8_1;
    const int ypu = (int) (GGML_PAD(Ku, MATRIX_ROW_PADDING) / QK8_1);
    const int ypd = (int) (GGML_PAD(Mu, MATRIX_ROW_PADDING) / QK8_1);
    const int yps = (int) (GGML_PAD(Ks, MATRIX_ROW_PADDING) / QK8_1);
    const int ypm = (int) (GGML_PAD(Ms, MATRIX_ROW_PADDING) / QK8_1);
    uint8_t * wu  = make_mxfp4((int64_t) n_exp * Mu * nbu, 0x1111);
    uint8_t * wd  = make_mxfp4((int64_t) n_exp * Ku * nbd, 0x2222);
    uint8_t * wsu = make_mxfp4((int64_t) Ms * nbs_u, 0x3333);
    uint8_t * wsd = make_mxfp4((int64_t) Ks * nbs_d, 0x4444);
    cudaStream_t s0, s1;
    CHECK_CUDA(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    cudaEvent_t ev_fork, ev_join;
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    for (int T : { 1, 2, 4, 8, 16, 32 }) {
        const int rows = n_ids * T;
        block_q8_1 * xr = make_q8(Ku, T, -2.0f, 2.0f);
        block_q8_1 * xs = make_q8(Ks, T, -2.0f, 2.0f);
        int32_t * ids = make_dev_ids(n_ids, T, n_exp, 0);
        float * up_out = dev_alloc<float>((size_t) rows * Mu);
        block_q8_1 * hq = dev_alloc<block_q8_1>((size_t) rows * ypd);
        float * dn_out = dev_alloc<float>((size_t) rows * Ku);
        float * s_up = dev_alloc<float>((size_t) T * Ms);
        block_q8_1 * s_q = dev_alloc<block_q8_1>((size_t) T * ypm);
        float * s_out = dev_alloc<float>((size_t) T * Ks);

        moe_coal_args au = {};
        au.vx = (const char *) wu; au.vy = xr; au.dst = up_out; au.ncols_x = Ku; au.nrows_x = Mu; au.stride_row_x = nbu;
        au.stride_channel_y = ypu; au.stride_col_y = ypu; au.nchannels_y = 1;
        au.stride_channel_dst = Mu; au.stride_col_dst = (int64_t) Mu * n_ids;
        moe_coal_args ad = {};
        ad.vx = (const char *) wd; ad.vy = hq; ad.dst = dn_out; ad.ncols_x = Mu; ad.nrows_x = Ku; ad.stride_row_x = nbd;
        ad.stride_channel_y = ypd; ad.stride_col_y = n_ids * ypd; ad.nchannels_y = n_ids;
        ad.stride_channel_dst = Ku; ad.stride_col_dst = (int64_t) Ku * n_ids;
        moe_fused_q8_args fr = {};
        fr.x = up_out; fr.q = hq; fr.ids = ids; fr.ne0 = Mu; fr.ne0_q = (int64_t) ypd * QK8_1; fr.scale = 1.0f; fr.cap = 1.0f;
        fr.n_exp = n_exp; fr.n_ids = n_ids; fr.ids_stride = n_ids;
        moe_fused_q8_args fs = {};
        fs.x = s_up; fs.q = s_q; fs.ne0 = Ms; fs.ne0_q = (int64_t) ypm * QK8_1; fs.scale = 1.0f; fs.cap = 1.0f;

        auto routed = [&](cudaStream_t st) {
            launch_ref<GGML_TYPE_MXFP4>(au, ids, n_ids, T, Mu * nbu, n_ids, st);
            launch_fused(fr, MOE_FUSED_LAYOUT_AOS, false, rows, st);
            launch_ref<GGML_TYPE_MXFP4>(ad, ids, n_ids, T, Ku * nbd, n_ids, st);
        };
        auto shared = [&](cudaStream_t st) {
            launch_gemv<false>(wsu, xs, s_up, Ms, nbs_u, yps, T, st);
            launch_fused(fs, MOE_FUSED_LAYOUT_AOS, false, T, st);
            launch_gemv<false>(wsd, s_q, s_out, Ks, nbs_d, ypm, T, st);
        };
        auto serial = [&] {
            routed(s0);
            shared(s0);
        };
        auto overlap = [&] {
            CHECK_CUDA(cudaEventRecord(ev_fork, s0));
            CHECK_CUDA(cudaStreamWaitEvent(s1, ev_fork, 0));
            shared(s1);
            CHECK_CUDA(cudaEventRecord(ev_join, s1));
            routed(s0);
            CHECK_CUDA(cudaStreamWaitEvent(s0, ev_join, 0));
        };
        auto capture = [&](auto && f) {
            cudaGraph_t g;
            cudaGraphExec_t e;
            CHECK_CUDA(cudaStreamBeginCapture(s0, cudaStreamCaptureModeGlobal));
            f();
            CHECK_CUDA(cudaStreamEndCapture(s0, &g));
            CHECK_CUDA(cudaGraphInstantiate(&e, g, 0));
            CHECK_CUDA(cudaGraphDestroy(g));
            return e;
        };
        auto outputs = [&] {
            CHECK_CUDA(cudaStreamSynchronize(s0));
            CHECK_CUDA(cudaStreamSynchronize(s1));
            std::vector<float> o = to_host(dn_out, (size_t) rows * Ku);
            const auto so = to_host(s_out, (size_t) T * Ks);
            o.insert(o.end(), so.begin(), so.end());
            return o;
        };
        auto reset = [&] {
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemset(dn_out, 0xff, (size_t) rows * Ku * sizeof(float)));
            CHECK_CUDA(cudaMemset(s_out, 0xff, (size_t) T * Ks * sizeof(float)));
        };

        auto matches = [](const std::vector<float> & a, const std::vector<float> & b) {
            return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        serial();
        const auto ref = outputs();
        reset();
        overlap();
        bool same = matches(outputs(), ref);
        cudaGraphExec_t g_serial  = capture(serial);
        cudaGraphExec_t g_overlap = capture(overlap);
        reset();
        CHECK_CUDA(cudaGraphLaunch(g_overlap, s0));
        same = matches(outputs(), ref) && same;
        reset();
        CHECK_CUDA(cudaGraphLaunch(g_serial, s0));
        same = matches(outputs(), ref) && same;

        float t_se = 0.0f, t_oe = 0.0f, t_sg = 0.0f, t_og = 0.0f;
        time_abba_us_on(s0, serial, overlap, 100, t_se, t_oe);
        time_abba_us_on(s0, [&] { CHECK_CUDA(cudaGraphLaunch(g_serial, s0)); },
                            [&] { CHECK_CUDA(cudaGraphLaunch(g_overlap, s0)); }, 100, t_sg, t_og);
        printf("[bench P4] T=%-2d  eager: serialized %7.2f us  overlapped %7.2f us (%+5.1f%%)  graph: serialized %7.2f us  overlapped %7.2f us (%+5.1f%%)  outputs %s\n",
               T, t_se, t_oe, pct_faster(t_se, t_oe), t_sg, t_og, pct_faster(t_sg, t_og), same ? "bit-identical" : "DIFFERENT");
        expect(same, "P4 serialized vs overlapped");

        CHECK_CUDA(cudaGraphExecDestroy(g_serial));
        CHECK_CUDA(cudaGraphExecDestroy(g_overlap));
        cudaFree(xr); cudaFree(xs); cudaFree(ids); cudaFree(up_out); cudaFree(hq); cudaFree(dn_out);
        cudaFree(s_up); cudaFree(s_q); cudaFree(s_out);
    }
    cudaEventDestroy(ev_fork);
    cudaEventDestroy(ev_join);
    cudaStreamDestroy(s0);
    cudaStreamDestroy(s1);
    cudaFree(wu); cudaFree(wd); cudaFree(wsu); cudaFree(wsd);
}

void bench(int n_exp, mm_buffers & B) {
    printf("\n[bench] times are per call (or per chain), averaged over 100-200 calls after 10 warmups\n");
    mm_buffers B2;
    bench_p1(n_exp);
    bench_p2(n_exp);
    bench_p3(n_exp, B, B2);
    bench_p4(n_exp);
    cudaFree(B2.w);
}

} // namespace

int main(int argc, char ** argv) {
    bool do_bench = true;
    int n_exp = 128;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--no-bench") == 0) {
            do_bench = false;
        } else if (strcmp(argv[i], "--n-exp") == 0 && i + 1 < argc) {
            n_exp = std::max(16, atoi(argv[++i]));
        }
    }
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s (sm_%d%d), n_exp=%d\n", prop.name, prop.major, prop.minor, n_exp);
    if (prop.major * 10 + prop.minor < 80) {
        printf("needs sm_80 or newer\n");
        return 2;
    }

    mm_buffers B;
    test_decode_and_conversion();
    test_relu2_q8();
    test_compaction_device();
    test_coalesced(n_exp, B);
    test_graph(n_exp, B);
    if (do_bench) {
        bench(n_exp, B);
    }
    cudaFree(B.w);
    printf("\n%d checks, %d failures, %d bench lines more than 3%% slower than before\n", g_checks, g_fail, g_slower);
    printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
