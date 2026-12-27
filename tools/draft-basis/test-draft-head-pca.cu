// Parity test and latency bench of the low-rank draft head screen (ggml/src/ggml-cuda/draft-head-pca.cu), without the ggml library.
//
//   nvcc -O3 -std=c++17 -arch=sm_86 -Xptxas=-v -o test-draft-head-pca tools/draft-basis/test-draft-head-pca.cu
//
//   test-draft-head-pca                                                synthetic parity tests only
//   test-draft-head-pca --head target.gguf --basis basis.bin           + the real output head: recall and latency
//                       [--rows states.f32] [--rank N] [--pick N] [--iters N] [--no-synthetic]
//
// Without --rows the queries of the real head test are random points of the basis. They show the loss of the quantized screen
// and of the pick, not how well the basis covers the drafter's hidden states. Only --rows (raw F32 rows) measures that.

#include "../../ggml/src/ggml-cuda/draft-head-pca.cu"
#include "../../src/llama-draft-head-pca.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK_CUDA(call) do { \
    const cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        exit(2); \
    } \
} while (0)

static int g_failed = 0;

static void report(const bool ok, const std::string & what) {
    printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    g_failed += !ok;
}

template <typename... Args>
static std::string strf(const char * fmt, Args... args) {
    char buf[512];
    snprintf(buf, sizeof(buf), fmt, args...);
    return buf;
}

template <typename T>
struct dev_buf {
    T *    ptr = nullptr;
    size_t n   = 0;
    explicit dev_buf(const size_t n) : n(n) { CHECK_CUDA(cudaMalloc((void **) &ptr, n*sizeof(T))); }
    explicit dev_buf(const std::vector<T> & v) : dev_buf(v.size()) { set(v.data(), v.size()); }
    dev_buf(const dev_buf &) = delete;
    dev_buf & operator=(const dev_buf &) = delete;
    ~dev_buf() { cudaFree(ptr); }
    void set(const T * src, const size_t count) { CHECK_CUDA(cudaMemcpy(ptr, src, count*sizeof(T), cudaMemcpyHostToDevice)); }
};

template <typename T>
static std::vector<T> download(const T * ptr, const size_t n) {
    std::vector<T> v(n);
    CHECK_CUDA(cudaMemcpy(v.data(), ptr, n*sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

static void parallel_for(const int64_t n, const std::function<void(int64_t, int64_t)> & f) {
    const int64_t n_threads = 4;
    std::vector<std::thread> threads;
    for (int64_t i = 0; i < n_threads; ++i) {
        threads.emplace_back(f, n*i/n_threads, n*(i + 1)/n_threads);
    }
    for (auto & t : threads) {
        t.join();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// host reference, after ggml-quants.c
// ---------------------------------------------------------------------------------------------------------------------

static float    from_half(const uint16_t v) { return __half2float(*reinterpret_cast<const half *>(&v)); }
static uint16_t to_half  (const float v)    { const half h = __float2half(v); return *reinterpret_cast<const uint16_t *>(&h); }

static uint16_t load_u16(const uint8_t * p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static void ref_quantize_q4_0(const float * x, uint8_t * y, const int64_t k) {
    for (int64_t i = 0; i < k/32; ++i, x += 32, y += 18) {
        float amax = 0.0f;
        float vmax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (amax < fabsf(x[j])) {
                amax = fabsf(x[j]);
                vmax = x[j];
            }
        }
        const float    d  = vmax/-8;
        const float    id = d ? 1.0f/d : 0.0f;
        const uint16_t h  = to_half(d);
        memcpy(y, &h, 2);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = std::min(15, (int) (int8_t) (x[j]*id + 8.5f));
            const uint8_t hi = std::min(15, (int) (int8_t) (x[j + 16]*id + 8.5f));
            y[2 + j] = lo | hi << 4;
        }
    }
}

static void ref_quantize_q8_0(const float * x, uint8_t * y, const int64_t k) {
    for (int64_t i = 0; i < k/32; ++i, x += 32, y += 34) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, fabsf(x[j]));
        }
        const float    d  = amax/127;
        const float    id = d ? 1.0f/d : 0.0f;
        const uint16_t h  = to_half(d);
        memcpy(y, &h, 2);
        for (int j = 0; j < 32; ++j) {
            y[2 + j] = (uint8_t) (int8_t) roundf(x[j]*id);
        }
    }
}

static size_t head_row_bytes(const draft_head_pca_head_type type, const int width) {
    switch (type) {
        case DRAFT_HEAD_PCA_HEAD_Q4_K: return width/256*144;
        case DRAFT_HEAD_PCA_HEAD_Q6_K: return width/256*210;
        case DRAFT_HEAD_PCA_HEAD_Q8_0: return width/32*34;
        case DRAFT_HEAD_PCA_HEAD_F16:  return width*2;
    }
    return 0;
}

static const char * head_name(const draft_head_pca_head_type type) {
    static const char * names[] = { "Q4_K", "Q6_K", "Q8_0", "F16" };
    return names[type];
}

static const char * screen_name(const draft_head_pca_screen_type type) {
    return type == DRAFT_HEAD_PCA_SCREEN_Q4_0 ? "Q4_0" : "Q8_0";
}

static void ref_dequantize(const draft_head_pca_head_type type, const uint8_t * x, float * y, const int width) {
    switch (type) {
        case DRAFT_HEAD_PCA_HEAD_Q4_K:
            for (int i = 0; i < width/256; ++i, x += 144) {
                const float     d    = from_half(load_u16(x));
                const float     dmin = from_half(load_u16(x + 2));
                const uint8_t * s    = x + 4;
                const uint8_t * q    = x + 16;
                for (int j = 0; j < 8; ++j) {
                    const int sc = j < 4 ? s[j]     & 63 : (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
                    const int mn = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4)  | ((s[j]     >> 6) << 4);
                    const float ds = d*sc;
                    const float dm = dmin*mn;
                    for (int l = 0; l < 32; ++l) {
                        *y++ = ds*((q[(j/2)*32 + l] >> (4*(j & 1))) & 0xF) - dm;
                    }
                }
            }
            break;
        case DRAFT_HEAD_PCA_HEAD_Q6_K:
            for (int i = 0; i < width/256; ++i, x += 210) {
                const float d = from_half(load_u16(x + 208));
                for (int n = 0; n < 2; ++n) {
                    const uint8_t * ql = x + n*64;
                    const uint8_t * qh = x + 128 + n*32;
                    const int8_t  * sc = (const int8_t *) x + 192 + n*8;
                    for (int m = 0; m < 4; ++m) {
                        for (int l = 0; l < 32; ++l) {
                            const int lo = (ql[(m & 1)*32 + l] >> (m >= 2 ? 4 : 0)) & 0xF;
                            const int hi = (qh[l] >> (2*m)) & 3;
                            *y++ = d*sc[2*m + l/16]*((lo | hi << 4) - 32);
                        }
                    }
                }
            }
            break;
        case DRAFT_HEAD_PCA_HEAD_Q8_0:
            for (int i = 0; i < width/32; ++i, x += 34) {
                const float d = from_half(load_u16(x));
                for (int j = 0; j < 32; ++j) {
                    *y++ = (int8_t) x[2 + j]*d;
                }
            }
            break;
        case DRAFT_HEAD_PCA_HEAD_F16:
            for (int i = 0; i < width; ++i) {
                y[i] = from_half(load_u16(x + 2*i));
            }
            break;
    }
}

static double ref_logit(const float * w, const float * x, const int width, const float logit_scale, const float softcap) {
    double s = 0.0;
    for (int i = 0; i < width; ++i) {
        s += (double) w[i]*x[i];
    }
    s *= logit_scale != 0.0f ? logit_scale : 1.0f;
    return softcap > 0.0f ? tanh(s/softcap)*softcap : s;
}

// rows of a random orthonormal basis
static std::vector<float> random_basis(const int rank, const int width, std::mt19937 & rng) {
    std::normal_distribution<float> normal;
    std::vector<float> p((size_t) rank*width);
    for (float & v : p) {
        v = normal(rng);
    }
    for (int r = 0; r < rank; ++r) {
        float * a = p.data() + (size_t) r*width;
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<float> c(r);
            parallel_for(r, [&](const int64_t i0, const int64_t i1) {
                for (int64_t i = i0; i < i1; ++i) {
                    const float * b = p.data() + (size_t) i*width;
                    double s = 0.0;
                    for (int k = 0; k < width; ++k) {
                        s += (double) a[k]*b[k];
                    }
                    c[i] = (float) s;
                }
            });
            for (int i = 0; i < r; ++i) {
                const float * b = p.data() + (size_t) i*width;
                for (int k = 0; k < width; ++k) {
                    a[k] -= c[i]*b[k];
                }
            }
        }
        double s = 0.0;
        for (int k = 0; k < width; ++k) {
            s += (double) a[k]*a[k];
        }
        for (int k = 0; k < width; ++k) {
            a[k] = (float) (a[k]/sqrt(s));
        }
    }
    return p;
}

static std::vector<uint16_t> to_half(const std::vector<float> & v) {
    std::vector<uint16_t> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        h[i] = to_half(v[i]);
    }
    return h;
}

// random points of the row space of p
static std::vector<float> random_queries(const std::vector<float> & p, const int rank, const int width, const int n, std::mt19937 & rng) {
    std::normal_distribution<float> normal;
    std::vector<float> x((size_t) n*width);
    for (int q = 0; q < n; ++q) {
        for (int r = 0; r < rank; ++r) {
            const float c = normal(rng);
            for (int k = 0; k < width; ++k) {
                x[(size_t) q*width + k] += c*p[(size_t) r*width + k];
            }
        }
    }
    return x;
}

struct host_screen {
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales;
};

static host_screen make_screen(const draft_head_pca_screen_type type, const std::vector<float> & s, const int64_t n_vocab, const int rank) {
    const size_t row_bytes = draft_head_pca_code_bytes(type, rank) + rank/32*2;
    std::vector<uint8_t> rows(row_bytes*n_vocab);
    parallel_for(n_vocab, [&](const int64_t v0, const int64_t v1) {
        for (int64_t v = v0; v < v1; ++v) {
            (type == DRAFT_HEAD_PCA_SCREEN_Q4_0 ? ref_quantize_q4_0 : ref_quantize_q8_0)(s.data() + v*rank, rows.data() + v*row_bytes, rank);
        }
    });
    host_screen res;
    res.codes .resize(draft_head_pca_code_bytes(type, rank)*n_vocab);
    res.scales.resize((size_t) rank/32*2*n_vocab);
    draft_head_pca_split_screen(type, rows.data(), n_vocab, rank, res.codes.data(), res.scales.data());
    return res;
}

// ---------------------------------------------------------------------------------------------------------------------
// bench kernels
// ---------------------------------------------------------------------------------------------------------------------

// x [n][width] times the basis [width][rank] (transposed), a block has 8 rows and 256 coordinates
static __global__ void __launch_bounds__(256) k_bench_project(
        const float * __restrict__ x, const float * __restrict__ basis_t, const int width, const int rank, const int n, float * __restrict__ out) {
    const int r  = blockIdx.x*256 + threadIdx.x;
    const int v0 = blockIdx.y*8;
    float acc[8] = {};
#pragma unroll 4
    for (int k = 0; k < width; ++k) {
        const float p = basis_t[(size_t) k*rank + r];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += p*x[(size_t) min(v0 + i, n - 1)*width + k];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (v0 + i < n) {
            out[(size_t) (v0 + i)*rank + r] = acc[i];
        }
    }
}

static constexpr int DENSE_ROWS = 64;

// the plain head product as the baseline: 64 rows and 2048 columns per block, the weights are read once for all rows of x
template <draft_head_pca_head_type HT, int T>
static __global__ void __launch_bounds__(256) k_bench_dense(
        const float * __restrict__ x, const uint8_t * __restrict__ head, const int width, const int n_vocab, const int stride, float * __restrict__ part) {
    using H = pca_head<HT>;

    __shared__ float s_part[8][T][DENSE_ROWS];

    const int  lane   = threadIdx.x & 31;
    const int  warp   = threadIdx.x >> 5;
    const int  sb     = blockIdx.x*8 + warp;
    const int  n_sb   = width/256;
    const int  v0     = blockIdx.y*DENSE_ROWS;
    const bool active = sb < n_sb;

    float xv[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            xv[t][k] = active ? x[(size_t) t*width + sb*256 + H::col(lane, k)] : 0.0f;
        }
    }
#pragma unroll 1
    for (int i = 0; i < DENSE_ROWS; i += 4) {
        typename H::data r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r[j] = H::load(head + ((size_t) min(v0 + i + j, n_vocab - 1)*n_sb + min(sb, n_sb - 1))*H::SB_BYTES, lane);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = pca_fold4(H::dot(r[0], lane, xv[t]), H::dot(r[1], lane, xv[t]), H::dot(r[2], lane, xv[t]), H::dot(r[3], lane, xv[t]), lane);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
            if (lane < 4) {
                s_part[warp][t][i + lane] = s;
            }
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int e = threadIdx.x; e < T*DENSE_ROWS; e += 256) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s += s_part[w][e/DENSE_ROWS][e%DENSE_ROWS];
        }
        part[((size_t) (e/DENSE_ROWS)*gridDim.x + blockIdx.x)*stride + v0 + e%DENSE_ROWS] = s;
    }
}

static __global__ void __launch_bounds__(256) k_bench_dense_sum(const float * __restrict__ part, const int n_part, const int stride, float * __restrict__ z) {
    const int v = blockIdx.x*256 + threadIdx.x;
    const int t = blockIdx.y;
    if (v < stride) {
        float s = 0.0f;
#pragma unroll 4
        for (int k = 0; k < n_part; ++k) {
            s += part[((size_t) t*n_part + k)*stride + v];
        }
        z[(size_t) t*stride + v] = s;
    }
}

// reads n 16-byte words: the rate memory-bound kernels are compared with
static __global__ void __launch_bounds__(256) k_bench_read(const uint4 * __restrict__ p, const size_t n, uint32_t * __restrict__ sink) {
    constexpr int U = 8;
    const size_t n_block = gridDim.x;
    uint32_t acc = 0;
#pragma unroll 1
    for (size_t i = (size_t) blockIdx.x*256*U + threadIdx.x; i + 256*(U - 1) < n; i += n_block*256*U) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            v[u] = p[i + 256*u];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
        }
    }
    if (acc == 0x9E3779B9u) {
        *sink = acc;
    }
}

template <draft_head_pca_head_type HT>
static void launch_dense(const float * x, const int n_rows, const void * head, const int width, const int n_vocab, float * part, float * z, cudaStream_t stream) {
    const int stride = pca_vocab_stride(n_vocab);
    const int n_part = (width + 2047)/2048;
    if (n_rows == 1) {
        k_bench_dense<HT, 1><<<dim3(n_part, stride/DENSE_ROWS), 256, 0, stream>>>(x, (const uint8_t *) head, width, n_vocab, stride, part);
    } else {
        k_bench_dense<HT, 7><<<dim3(n_part, stride/DENSE_ROWS), 256, 0, stream>>>(x, (const uint8_t *) head, width, n_vocab, stride, part);
    }
    k_bench_dense_sum<<<dim3((stride + 255)/256, n_rows), 256, 0, stream>>>(part, n_part, stride, z);
}

static void dense(const draft_head_pca_head_type type, const float * x, const int n_rows, const void * head, const int width, const int n_vocab,
        float * part, float * z, cudaStream_t stream) {
    switch (type) {
        case DRAFT_HEAD_PCA_HEAD_Q4_K: launch_dense<DRAFT_HEAD_PCA_HEAD_Q4_K>(x, n_rows, head, width, n_vocab, part, z, stream); break;
        case DRAFT_HEAD_PCA_HEAD_Q6_K: launch_dense<DRAFT_HEAD_PCA_HEAD_Q6_K>(x, n_rows, head, width, n_vocab, part, z, stream); break;
        case DRAFT_HEAD_PCA_HEAD_Q8_0: launch_dense<DRAFT_HEAD_PCA_HEAD_Q8_0>(x, n_rows, head, width, n_vocab, part, z, stream); break;
        case DRAFT_HEAD_PCA_HEAD_F16:  launch_dense<DRAFT_HEAD_PCA_HEAD_F16> (x, n_rows, head, width, n_vocab, part, z, stream); break;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// synthetic tests
// ---------------------------------------------------------------------------------------------------------------------

static std::vector<int> best_ids(const float * z, const int n, const int k) {
    std::vector<int> ids(n);
    for (int i = 0; i < n; ++i) {
        ids[i] = i;
    }
    const int m = std::min(n, k);
    std::partial_sort(ids.begin(), ids.begin() + m, ids.end(), [&](const int a, const int b) { return z[a] != z[b] ? z[a] > z[b] : a < b; });
    ids.resize(m);
    return ids;
}

// exactly low-rank F16 head: the screen must find the true best tokens and return their exact logits in order
static void test_low_rank(const int n_vocab, const int width, const int rank, std::mt19937 & rng) {
    printf("low-rank head: n_vocab %d width %d rank %d\n", n_vocab, width, rank);
    const std::vector<float> p = random_basis(rank, width, rng);
    std::vector<float> head((size_t) n_vocab*width);
    const uint32_t seed = rng();
    parallel_for(n_vocab, [&](const int64_t v0, const int64_t v1) {
        for (int64_t v = v0; v < v1; ++v) {
            std::mt19937 gen(seed + (uint32_t) v);
            std::normal_distribution<float> normal(0.0f, 0.02f);
            float * h = head.data() + v*width;
            for (int r = 0; r < rank; ++r) {
                const float c = normal(gen);
                for (int k = 0; k < width; ++k) {
                    h[k] += c*p[(size_t) r*width + k];
                }
            }
        }
    });
    const std::vector<uint16_t> head_h = to_half(head);
    std::vector<float> s((size_t) n_vocab*rank);
    parallel_for(n_vocab, [&](const int64_t v0, const int64_t v1) {
        for (int64_t v = v0; v < v1; ++v) {
            for (int k = 0; k < width; ++k) {
                head[v*width + k] = from_half(head_h[v*width + k]);
            }
            for (int r = 0; r < rank; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < width; ++k) {
                    acc += head[v*width + k]*p[(size_t) r*width + k];
                }
                s[v*rank + r] = acc;
            }
        }
    });

    const int n_q   = DRAFT_HEAD_PCA_MAX_ROWS;
    const int top_k = 16;
    const std::vector<float> x = random_queries(p, rank, width, n_q, rng);
    std::vector<float> truth((size_t) n_q*n_vocab);
    const float logit_scale = 1.5f;
    const float softcap     = 30.0f;
    parallel_for(n_vocab, [&](const int64_t v0, const int64_t v1) {
        for (int64_t v = v0; v < v1; ++v) {
            for (int q = 0; q < n_q; ++q) {
                truth[(size_t) q*n_vocab + v] = (float) ref_logit(head.data() + v*width, x.data() + (size_t) q*width, width, logit_scale, softcap);
            }
        }
    });

    dev_buf<float>    d_x(x);
    dev_buf<uint16_t> d_p(to_half(p));
    dev_buf<uint16_t> d_head(head_h);
    dev_buf<int32_t>  d_ids((size_t) n_q*top_k);
    dev_buf<float>    d_scores((size_t) n_q*top_k);
    for (const auto screen_type : { DRAFT_HEAD_PCA_SCREEN_Q4_0, DRAFT_HEAD_PCA_SCREEN_Q8_0 }) {
        const host_screen screen = make_screen(screen_type, s, n_vocab, rank);
        dev_buf<uint8_t> d_codes(screen.codes);
        dev_buf<uint8_t> d_scales(screen.scales);
        for (int n_rows = 1; n_rows <= n_q; ++n_rows) {
            draft_head_pca_args a = { n_rows, width, rank, n_vocab, 256, top_k, screen_type, DRAFT_HEAD_PCA_HEAD_F16, logit_scale, softcap,
                d_x.ptr, d_p.ptr, d_codes.ptr, d_scales.ptr, d_head.ptr, nullptr, d_ids.ptr, d_scores.ptr };
            dev_buf<char> scratch(draft_head_pca_scratch_size(a));
            a.scratch = scratch.ptr;
            const bool launched = draft_head_pca_launch(a, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            const auto ids    = download(d_ids.ptr,    (size_t) n_rows*top_k);
            const auto scores = download(d_scores.ptr, (size_t) n_rows*top_k);
            int   hit_1  = 0;
            int   hit_k  = 0;
            float err    = 0.0f;
            bool  sorted = true;
            for (int q = 0; q < n_rows; ++q) {
                const float * tq   = truth.data() + (size_t) q*n_vocab;
                const auto    best = best_ids(tq, n_vocab, top_k);
                const int   * got  = ids.data() + (size_t) q*top_k;
                hit_1 += got[0] == best[0];
                for (int k = 0; k < top_k; ++k) {
                    hit_k += std::find(got, got + top_k, best[k]) != got + top_k;
                    const float z = scores[(size_t) q*top_k + k];
                    err    = std::max(err, got[k] >= 0 && got[k] < n_vocab ? fabsf(z - tq[got[k]]) : INFINITY);
                    sorted = sorted && (k == 0 || scores[(size_t) q*top_k + k - 1] >= z);
                }
            }
            report(launched && hit_1 == n_rows && hit_k == n_rows*top_k && err < 2e-4f && sorted, strf("%s screen, T=%d: top-1 %d/%d, top-%d %d/%d, max logit error %.1e",
                screen_name(screen_type), n_rows, hit_1, n_rows, top_k, hit_k, n_rows*top_k, err));
        }
    }

    // a NaN or Inf in x must not produce candidates, and must not touch the other rows
    std::vector<float> bad = x;
    bad[5]                    = NAN;
    bad[(size_t) 2*width + 7] = INFINITY;
    d_x.set(bad.data(), bad.size());
    const host_screen screen = make_screen(DRAFT_HEAD_PCA_SCREEN_Q4_0, s, n_vocab, rank);
    dev_buf<uint8_t> d_codes(screen.codes);
    dev_buf<uint8_t> d_scales(screen.scales);
    draft_head_pca_args a = { 3, width, rank, n_vocab, 256, top_k, DRAFT_HEAD_PCA_SCREEN_Q4_0, DRAFT_HEAD_PCA_HEAD_F16, logit_scale, softcap,
        d_x.ptr, d_p.ptr, d_codes.ptr, d_scales.ptr, d_head.ptr, nullptr, d_ids.ptr, d_scores.ptr };
    dev_buf<char> scratch(draft_head_pca_scratch_size(a));
    a.scratch = scratch.ptr;
    draft_head_pca_launch(a, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    const auto ids  = download(d_ids.ptr, (size_t) 3*top_k);
    const auto best = best_ids(truth.data() + n_vocab, n_vocab, top_k);
    bool ok = true;
    for (int k = 0; k < top_k; ++k) {
        ok = ok && ids[k] == -1 && ids[(size_t) 2*top_k + k] == -1 && ids[(size_t) top_k + k] == best[k];
    }
    report(ok, "NaN and Inf rows give no candidates, the row between them is unchanged");
}

// heads of random bits: every bit pattern of a format has to score like the reference
static void test_rescore(const draft_head_pca_head_type type, const int width, std::mt19937 & rng) {
    const int    n_vocab   = 3000;
    const int    rank      = 256;
    const int    n_rows    = 7;
    const int    top_k     = 16;
    const size_t row_bytes = head_row_bytes(type, width);
    std::normal_distribution<float> normal;

    std::vector<uint8_t> head(row_bytes*n_vocab);
    for (uint8_t & v : head) {
        v = (uint8_t) rng();
    }
    // only the FP16 scales need sane values
    auto set_half = [&](const size_t off) {
        const uint16_t h = to_half(normal(rng)*0.01f);
        memcpy(head.data() + off, &h, 2);
    };
    switch (type) {
        case DRAFT_HEAD_PCA_HEAD_Q4_K: for (size_t i = 0; i < head.size(); i += 144) { set_half(i); set_half(i + 2); } break;
        case DRAFT_HEAD_PCA_HEAD_Q6_K: for (size_t i = 0; i < head.size(); i += 210) { set_half(i + 208); }            break;
        case DRAFT_HEAD_PCA_HEAD_Q8_0: for (size_t i = 0; i < head.size(); i += 34)  { set_half(i); }                  break;
        case DRAFT_HEAD_PCA_HEAD_F16:  for (size_t i = 0; i < head.size(); i += 2)   { set_half(i); }                  break;
    }
    std::vector<float> x((size_t) n_rows*width);
    std::vector<float> s((size_t) n_vocab*rank);
    for (float & v : x) { v = normal(rng); }
    for (float & v : s) { v = normal(rng); }

    const host_screen screen = make_screen(DRAFT_HEAD_PCA_SCREEN_Q8_0, s, n_vocab, rank);
    dev_buf<float>    d_x(x);
    dev_buf<uint16_t> d_p(to_half(random_basis(rank, width, rng)));
    dev_buf<uint8_t>  d_head(head);
    dev_buf<uint8_t>  d_codes(screen.codes);
    dev_buf<uint8_t>  d_scales(screen.scales);
    dev_buf<int32_t>  d_ids((size_t) n_rows*top_k);
    dev_buf<float>    d_scores((size_t) n_rows*top_k);
    draft_head_pca_args a = { n_rows, width, rank, n_vocab, 300, top_k, DRAFT_HEAD_PCA_SCREEN_Q8_0, type, 0.0f, 0.0f,
        d_x.ptr, d_p.ptr, d_codes.ptr, d_scales.ptr, d_head.ptr, nullptr, d_ids.ptr, d_scores.ptr };
    dev_buf<char> scratch(draft_head_pca_scratch_size(a));
    a.scratch = scratch.ptr;
    draft_head_pca_launch(a, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    const auto view  = draft_head_pca_scratch_view(a);
    const auto cand  = download(view.cand,  (size_t) n_rows*DRAFT_HEAD_PCA_MAX_PICK);
    const auto cnt   = download(view.cnt,   n_rows);
    const auto exact = download(view.exact, (size_t) n_rows*DRAFT_HEAD_PCA_MAX_PICK);
    const auto ids   = download(d_ids.ptr,    (size_t) n_rows*top_k);
    const auto got   = download(d_scores.ptr, (size_t) n_rows*top_k);

    double err = 0.0;
    bool   ok  = true;
    std::vector<float> w(width);
    for (int q = 0; q < n_rows; ++q) {
        ok = ok && cnt[q] >= a.pick && cnt[q] <= DRAFT_HEAD_PCA_MAX_PICK;
        std::vector<std::pair<float, int>> all;
        for (int i = 0; ok && i < cnt[q]; ++i) {
            const int id = cand[(size_t) q*DRAFT_HEAD_PCA_MAX_PICK + i];
            const float z = exact[(size_t) q*DRAFT_HEAD_PCA_MAX_PICK + i];
            ref_dequantize(type, head.data() + id*row_bytes, w.data(), width);
            double norm = 0.0;
            for (int k = 0; k < width; ++k) {
                norm += fabs((double) w[k]*x[(size_t) q*width + k]);
            }
            err = std::max(err, fabs(z - ref_logit(w.data(), x.data() + (size_t) q*width, width, 0.0f, 0.0f))/norm);
            all.emplace_back(-z, id);
        }
        std::sort(all.begin(), all.end());
        for (int k = 0; ok && k < top_k; ++k) {
            ok = ids[(size_t) q*top_k + k] == all[k].second && got[(size_t) q*top_k + k] == -all[k].first;
        }
    }
    report(ok && err < 1e-6, strf("%s rows, width %d: max logit error %.1e of sum |w x|, order (score, id)", head_name(type), width, err));
}

// score rows that are hard to cut, straight into the pick
static void test_pick(std::mt19937 & rng) {
    printf("candidate pick\n");
    std::normal_distribution<float> normal;
    struct test_case {
        std::string        name;
        std::vector<float> z;
        bool               ties;
    };
    auto gen = [&](const int n, const std::function<float(int)> & f) {
        std::vector<float> z(n);
        for (int i = 0; i < n; ++i) {
            z[i] = f(i);
        }
        return z;
    };
    const int N = 40000;
    std::vector<test_case> cases;
    cases.push_back({ "normal",                      gen(N, [&](int)   { return normal(rng); }), false });
    cases.push_back({ "full size",                   gen(DRAFT_HEAD_PCA_MAX_VOCAB, [&](int) { return normal(rng); }), false });
    cases.push_back({ "one far outlier",             gen(N, [&](int i) { return i == 777 ? 1e6f : normal(rng); }), false });
    cases.push_back({ "all equal",                   gen(N, [&](int)   { return 1.25f; }), true });
    cases.push_back({ "3000 tokens tied for first",  gen(N, [&](int i) { return i % 13 == 5 ? 7.0f : normal(rng); }), true });
    cases.push_back({ "100 better, 3000 tied",       gen(N, [&](int i) { return i % 400 == 3 ? 9.0f + normal(rng)*0.1f : i % 13 == 5 ? 7.0f : 0.0f; }), true });
    cases.push_back({ "integer scores",              gen(N, [&](int)   { return roundf(normal(rng)*2.0f); }), true });
    cases.push_back({ "best scores in one group",    gen(N, [&](int i) { return i < 64 ? 100.0f + i : -1.0f - 1e-3f*(i % 5000); }), false });
    cases.push_back({ "ramp",                        gen(N, [&](int i) { return (float) i; }), false });
    cases.push_back({ "range beyond FLT_MAX",        gen(N, [&](int i) { return i % 2 ? 3e38f : -3e38f; }), true });
    cases.push_back({ "equal group maxima",          gen(N, [&](int i) { return i % 64 == 0 ? 1.0f : -1.0f - 1e-4f*i; }), false });
    cases.push_back({ "100 tokens",                  gen(100,  [&](int) { return normal(rng); }), false });
    cases.push_back({ "5000 tokens, few groups",     gen(5000, [&](int) { return normal(rng); }), false });
    cases.push_back({ "half invalid",                gen(N, [&](int i) { return i % 2 ? normal(rng) : -FLT_MAX; }), false });
    cases.push_back({ "40 valid",                    gen(N, [&](int i) { return i % 1000 == 1 ? normal(rng) : -FLT_MAX; }), false });
    cases.push_back({ "none valid",                  gen(N, [&](int)   { return -FLT_MAX; }), true });

    for (const auto & tc : cases) {
        const int n      = (int) tc.z.size();
        const int stride = pca_vocab_stride(n);
        std::vector<float> z(tc.z);
        z.resize(stride, -FLT_MAX);
        std::vector<float> gmax(stride/PCA_GROUP);
        for (size_t g = 0; g < gmax.size(); ++g) {
            gmax[g] = *std::max_element(z.begin() + g*PCA_GROUP, z.begin() + (g + 1)*PCA_GROUP);
        }
        int    n_finite = 0;
        double lowest   = FLT_MAX;
        double highest  = -FLT_MAX;
        for (const float v : tc.z) {
            if (v != -FLT_MAX) {
                n_finite++;
                lowest  = std::min(lowest,  (double) v);
                highest = std::max(highest, (double) v);
            }
        }
        dev_buf<float>   d_z(z);
        dev_buf<float>   d_gmax(gmax);
        dev_buf<int32_t> d_cand(PCA_MAX_PICK);
        dev_buf<int32_t> d_cnt(1);
        const auto order = best_ids(z.data(), n, PCA_MAX_PICK);
        bool        ok = true;
        std::string counts;
        for (const int want : { 16, 256, 512 }) {
            k_pca_pick<<<1, PCA_PICK_BLOCK, 0, nullptr>>>(d_z.ptr, d_gmax.ptr, n, stride, want, d_cand.ptr, d_cnt.ptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            const int cnt  = download(d_cnt.ptr, 1)[0];
            const int need = std::min(want, n_finite);
            counts += strf(" %d/%d", cnt, want);
            ok = ok && cnt >= need && cnt <= std::min(PCA_MAX_PICK, n_finite);
            if (!ok) {
                break;
            }
            auto cand = download(d_cand.ptr, cnt);
            std::sort(cand.begin(), cand.end());
            ok = std::adjacent_find(cand.begin(), cand.end()) == cand.end() && (cnt == 0 || (cand.front() >= 0 && cand.back() < n));
            // nothing left out is better than the worst listed token by more than the resolution of the distance
            const double res = n_finite > 0 ? (highest - lowest)/(1 << 23) : 0.0;
            double worst = FLT_MAX;
            for (const int id : cand) {
                worst = std::min(worst, (double) z[id]);
            }
            for (int i = 0; ok && i < n; ++i) {
                ok = z[i] <= worst + res || std::binary_search(cand.begin(), cand.end(), i);
            }
            ok = ok && (cnt == 0 || worst != -FLT_MAX);
            if (ok && tc.ties) {
                // equal scores: the lowest ids
                std::vector<int> expect(order.begin(), order.begin() + need);
                std::sort(expect.begin(), expect.end());
                ok = std::includes(cand.begin(), cand.end(), expect.begin(), expect.end());
            }
        }
        report(ok, tc.name + ":" + counts);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// real output head
// ---------------------------------------------------------------------------------------------------------------------

// output.weight of a GGUF, other tensors may have types this file does not know
struct gguf_head {
    const uint8_t *          map  = nullptr;
    size_t                   size = 0;
    const uint8_t *          data = nullptr;
    int                      width   = 0;
    int                      n_vocab = 0;
    draft_head_pca_head_type type = DRAFT_HEAD_PCA_HEAD_F16;

    template <typename T> T get(size_t & pos) const {
        if (pos + sizeof(T) > size) {
            fprintf(stderr, "truncated GGUF\n");
            exit(2);
        }
        T v;
        memcpy(&v, map + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string get_string(size_t & pos) const {
        const uint64_t n = get<uint64_t>(pos);
        if (n > size - pos) {
            fprintf(stderr, "truncated GGUF\n");
            exit(2);
        }
        std::string s((const char *) map + pos, n);
        pos += n;
        return s;
    }
    static size_t scalar_size(const uint32_t t) {
        static const size_t sizes[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
        return t < 13 ? sizes[t] : 0;
    }
    void skip_value(size_t & pos, const uint32_t t) const {
        if (t == 8) {
            get_string(pos);
        } else if (t == 9) {
            const uint32_t et = get<uint32_t>(pos);
            const uint64_t n  = get<uint64_t>(pos);
            if (scalar_size(et) != 0) {
                pos += n*scalar_size(et);
            } else {
                for (uint64_t i = 0; i < n; ++i) {
                    skip_value(pos, et);
                }
            }
        } else {
            pos += scalar_size(t);
        }
    }

    explicit gguf_head(const char * path) {
        const int fd = open(path, O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) != 0) {
            perror(path);
            exit(2);
        }
        size = st.st_size;
        map  = (const uint8_t *) mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        size_t pos = 0;
        if (map == MAP_FAILED || get<uint32_t>(pos) != 0x46554747u) {
            fprintf(stderr, "%s is not a GGUF file\n", path);
            exit(2);
        }
        pos += 4;
        const uint64_t n_tensors = get<uint64_t>(pos);
        const uint64_t n_kv      = get<uint64_t>(pos);
        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = get_string(pos);
            const uint32_t    t   = get<uint32_t>(pos);
            size_t at = pos;
            if (key == "general.alignment" && t == 4) {
                align = get<uint32_t>(at);
            }
            skip_value(pos, t);
        }
        uint64_t offset = UINT64_MAX;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            const std::string name = get_string(pos);
            uint64_t ne[4] = { 1, 1, 1, 1 };
            const uint32_t n_dims = get<uint32_t>(pos);
            for (uint32_t d = 0; d < n_dims && d < 4; ++d) {
                ne[d] = get<uint64_t>(pos);
            }
            const uint32_t t   = get<uint32_t>(pos);
            const uint64_t off = get<uint64_t>(pos);
            if (name == "output.weight") {
                static const std::map<uint32_t, draft_head_pca_head_type> types = {
                    { 1, DRAFT_HEAD_PCA_HEAD_F16 }, { 8, DRAFT_HEAD_PCA_HEAD_Q8_0 }, { 12, DRAFT_HEAD_PCA_HEAD_Q4_K }, { 14, DRAFT_HEAD_PCA_HEAD_Q6_K } };
                if (types.count(t) == 0) {
                    fprintf(stderr, "output.weight has unsupported type %u\n", t);
                    exit(2);
                }
                type    = types.at(t);
                width   = (int) ne[0];
                n_vocab = (int) ne[1];
                offset  = off;
            }
        }
        if (offset == UINT64_MAX) {
            fprintf(stderr, "%s has no output.weight\n", path);
            exit(2);
        }
        data = map + (pos + align - 1)/align*align + offset;
        if (data + head_row_bytes(type, width)*n_vocab > map + size) {
            fprintf(stderr, "truncated GGUF\n");
            exit(2);
        }
    }
    ~gguf_head() { munmap((void *) map, size); }
};

static float median(std::vector<float> v) {
    std::nth_element(v.begin(), v.begin() + v.size()/2, v.end());
    return v[v.size()/2];
}

// medians in ms of the parts of f, which gets a callback that marks the end of a part
static std::vector<float> time_parts(const int n_parts, const int n_iter, const std::function<void(const std::function<void()> &)> & f) {
    std::vector<cudaEvent_t> ev(n_parts + 1);
    for (auto & e : ev) {
        CHECK_CUDA(cudaEventCreate(&e));
    }
    std::vector<std::vector<float>> ms(n_parts + 1);
    for (int it = -3; it < n_iter; ++it) {
        int i = 0;
        CHECK_CUDA(cudaEventRecord(ev[i++], nullptr));
        f([&]() { CHECK_CUDA(cudaEventRecord(ev[i++], nullptr)); });
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int k = 0; it >= 0 && k <= n_parts; ++k) {
            float t = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&t, ev[k < n_parts ? k : 0], ev[k < n_parts ? k + 1 : n_parts]));
            ms[k].push_back(t);
        }
    }
    for (auto & e : ev) {
        cudaEventDestroy(e);
    }
    std::vector<float> res;
    for (const auto & v : ms) {
        res.push_back(median(v));
    }
    return res; // [n_parts] is the total
}

struct options {
    const char * head_path  = nullptr;
    const char * basis_path = nullptr;
    const char * rows_path  = nullptr;
    int          rank       = 768; // of the random basis used without --basis
    int          pick       = 256;
    int          iters      = 50;
    int          n_vocab    = 0;   // limit, 0 = all
    int          queries    = 56;
    bool         synthetic  = true;
};

static void test_real_head(const options & opt, std::mt19937 & rng) {
    const gguf_head h(opt.head_path);
    const int       n_vocab   = opt.n_vocab > 0 ? std::min(opt.n_vocab, h.n_vocab) : h.n_vocab;
    const int       width     = h.width;
    const size_t    row_bytes = head_row_bytes(h.type, width);
    const int       top_k     = 16;
    int             rank      = opt.rank;
    printf("\noutput.weight of %s: %s [%d, %d], %.1f MB\n", opt.head_path, head_name(h.type), width, n_vocab, row_bytes*n_vocab/1e6);

    std::vector<float> p;
    if (opt.basis_path != nullptr) {
        llama_draft_head_pca_basis b;
        const char * why = llama_draft_head_pca_read(opt.basis_path, b);
        if (why != nullptr || (int) b.hdr.width != width || b.hdr.rank % 256 != 0) {
            fprintf(stderr, "%s: %s\n", opt.basis_path, why != nullptr ? why : "the width or rank does not fit");
            exit(2);
        }
        rank = b.hdr.rank;
        p.resize((size_t) rank*width);
        for (size_t i = 0; i < p.size(); ++i) {
            if (b.hdr.dtype == LLAMA_DRAFT_HEAD_PCA_F16) {
                p[i] = from_half(load_u16(b.data.data() + 2*i));
            } else {
                memcpy(&p[i], b.data.data() + 4*i, 4);
            }
        }
        printf("basis: rank %d, checkpoint %016llx, %s\n", rank, (unsigned long long) b.hdr.ckpt_hash, b.meta.c_str());
    } else {
        p = random_basis(rank, width, rng);
        printf("basis: random, rank %d\n", rank);
    }

    std::vector<float> x;
    if (opt.rows_path != nullptr) {
        std::ifstream f(opt.rows_path, std::ios::binary);
        x.resize((size_t) opt.queries*width);
        f.read((char *) x.data(), x.size()*sizeof(float));
        x.resize((size_t) f.gcount()/sizeof(float)/width/7*7*width);
        if (x.empty()) {
            fprintf(stderr, "%s: needs at least 7 F32 rows of width %d\n", opt.rows_path, width);
            exit(2);
        }
    } else {
        x = random_queries(p, rank, width, std::max(7, opt.queries/7*7), rng);
    }
    const int n_q = (int) (x.size()/width);

    dev_buf<uint8_t> d_head(row_bytes*n_vocab);
    d_head.set(h.data, d_head.n);

    // S = head * P^T from the dequantized rows
    std::vector<float> s((size_t) n_vocab*rank);
    {
        std::vector<float> pt(p.size());
        for (int r = 0; r < rank; ++r) {
            for (int k = 0; k < width; ++k) {
                pt[(size_t) k*rank + r] = p[(size_t) r*width + k];
            }
        }
        const int chunk = 4096;
        std::vector<float> rows((size_t) chunk*width);
        dev_buf<float> d_pt(pt);
        dev_buf<float> d_rows(rows.size());
        dev_buf<float> d_s((size_t) chunk*rank);
        for (int v0 = 0; v0 < n_vocab; v0 += chunk) {
            const int n = std::min(chunk, n_vocab - v0);
            parallel_for(n, [&](const int64_t i0, const int64_t i1) {
                for (int64_t i = i0; i < i1; ++i) {
                    ref_dequantize(h.type, h.data + (v0 + i)*row_bytes, rows.data() + i*width, width);
                }
            });
            d_rows.set(rows.data(), (size_t) n*width);
            k_bench_project<<<dim3(rank/256, (n + 7)/8), 256, 0, nullptr>>>(d_rows.ptr, d_pt.ptr, width, rank, n, d_s.ptr);
            CHECK_CUDA(cudaMemcpy(s.data() + (size_t) v0*rank, d_s.ptr, (size_t) n*rank*sizeof(float), cudaMemcpyDeviceToHost));
        }
    }

    // the plain head product is the truth, checked against the host on a few rows
    const int stride = pca_vocab_stride(n_vocab);
    dev_buf<float> d_x(x);
    dev_buf<float> d_part((size_t) 7*((width + 2047)/2048)*stride);
    dev_buf<float> d_z((size_t) 7*stride);
    std::vector<std::vector<float>> truth;
    double err = 0.0;
    std::vector<float> w(width);
    for (int q0 = 0; q0 < n_q; q0 += 7) {
        dense(h.type, d_x.ptr + (size_t) q0*width, 7, d_head.ptr, width, n_vocab, d_part.ptr, d_z.ptr, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        const auto z = download(d_z.ptr, (size_t) 7*stride);
        for (int t = 0; t < 7; ++t) {
            truth.emplace_back(z.begin() + (size_t) t*stride, z.begin() + (size_t) t*stride + n_vocab);
            const int v = rng() % n_vocab;
            ref_dequantize(h.type, h.data + v*row_bytes, w.data(), width);
            double norm = 0.0;
            for (int k = 0; k < width; ++k) {
                norm += fabs((double) w[k]*x[(size_t) (q0 + t)*width + k]);
            }
            err = std::max(err, fabs(truth.back()[v] - ref_logit(w.data(), x.data() + (size_t) (q0 + t)*width, width, 0.0f, 0.0f))/norm);
        }
    }
    report(err < 1e-6, strf("full head product against the host: max error %.1e of sum |w x|", err));

    dev_buf<uint16_t> d_p(to_half(p));
    dev_buf<int32_t>  d_ids((size_t) 7*top_k);
    dev_buf<float>    d_scores((size_t) 7*top_k);

    // memory rate, and with it the least time any kernel needs to read the head
    dev_buf<uint32_t> d_sink(1);
    const float  ms_read = time_parts(1, opt.iters, [&](const std::function<void()> & mark) {
        k_bench_read<<<1024, 256, 0, nullptr>>>((const uint4 *) d_head.ptr, d_head.n/16, d_sink.ptr);
        mark();
    })[0];
    const double gbps = d_head.n/1e6/ms_read;
    printf("\nrecall of the screen on %d %s\n", n_q, opt.rows_path != nullptr ? "hidden states" : "random points of the basis (screen and pick loss only, not basis coverage)");

    struct timing {
        draft_head_pca_screen_type type;
        int                        n_rows;
        std::vector<float>         ms;
        double                     mb;
    };
    std::vector<timing> timings;
    for (const auto screen_type : { DRAFT_HEAD_PCA_SCREEN_Q4_0, DRAFT_HEAD_PCA_SCREEN_Q8_0 }) {
        const host_screen screen = make_screen(screen_type, s, n_vocab, rank);
        dev_buf<uint8_t> d_codes(screen.codes);
        dev_buf<uint8_t> d_scales(screen.scales);
        draft_head_pca_args a = { 7, width, rank, n_vocab, opt.pick, top_k, screen_type, h.type, 0.0f, 0.0f,
            d_x.ptr, d_p.ptr, d_codes.ptr, d_scales.ptr, d_head.ptr, nullptr, d_ids.ptr, d_scores.ptr };
        dev_buf<char> scratch(draft_head_pca_scratch_size(a));
        a.scratch = scratch.ptr;

        double score_err = 0.0;
        for (const int pick : { 64, 128, 256, 512 }) {
            a.pick = pick;
            int64_t hit_1  = 0;
            int64_t hit_k  = 0;
            int64_t n_cand = 0;
            for (int q0 = 0; q0 < n_q; q0 += 7) {
                a.x = d_x.ptr + (size_t) q0*width;
                if (!draft_head_pca_launch(a, nullptr)) {
                    report(false, "shapes not supported by the screen");
                    return;
                }
                CHECK_CUDA(cudaDeviceSynchronize());
                const auto ids    = download(d_ids.ptr,    (size_t) 7*top_k);
                const auto scores = download(d_scores.ptr, (size_t) 7*top_k);
                const auto cnt    = download(draft_head_pca_scratch_view(a).cnt, 7);
                for (int t = 0; t < 7; ++t) {
                    const auto & tz   = truth[q0 + t];
                    const auto   best = best_ids(tz.data(), n_vocab, top_k);
                    const int  * got  = ids.data() + (size_t) t*top_k;
                    n_cand += cnt[t];
                    hit_1  += got[0] == best[0];
                    for (int k = 0; k < top_k; ++k) {
                        hit_k += std::find(got, got + top_k, best[k]) != got + top_k;
                        score_err = std::max(score_err, got[k] < 0 ? INFINITY : fabs((double) scores[(size_t) t*top_k + k] - tz[got[k]])/std::max(1.0, fabs((double) tz[best[0]])));
                    }
                }
            }
            printf("  %s screen, pick %3d: top-1 %6.2f%%, top-%d %6.2f%%, %.0f candidates per row\n", screen_name(screen_type), pick,
                100.0*hit_1/n_q, top_k, 100.0*hit_k/(n_q*top_k), (double) n_cand/n_q);
        }
        report(score_err < 1e-4, strf("%s screen: exact scores equal the full head's, max relative error %.1e", screen_name(screen_type), score_err));

        a.x    = d_x.ptr;
        a.pick = opt.pick;
        for (const int n_rows : { 1, 7 }) {
            a.n_rows = n_rows;
            timings.push_back({ screen_type, n_rows, time_parts(3, opt.iters, [&](const std::function<void()> & mark) {
                draft_head_pca_stage1_score(a, nullptr); mark();
                draft_head_pca_stage1_pick (a, nullptr); mark();
                draft_head_pca_stage2      (a, nullptr); mark();
            }), (screen.codes.size() + screen.scales.size() + (double) d_p.n*2)/1e6 });
        }
    }

    // the baselines leave out their top-k, and the read time below is a bound for any implementation of them
    const int n_short = std::min(65536, n_vocab);
    std::map<int, std::pair<float, float>> base;
    for (const int n_rows : { 1, 7 }) {
        base[n_rows] = {
            time_parts(1, opt.iters, [&](const std::function<void()> & mark) { dense(h.type, d_x.ptr, n_rows, d_head.ptr, width, n_short, d_part.ptr, d_z.ptr, nullptr); mark(); })[0],
            time_parts(1, opt.iters, [&](const std::function<void()> & mark) { dense(h.type, d_x.ptr, n_rows, d_head.ptr, width, n_vocab, d_part.ptr, d_z.ptr, nullptr); mark(); })[0],
        };
    }
    const double floor_full  = d_head.n/1e6/gbps;
    const double floor_short = floor_full*n_short/n_vocab;
    printf("\nlatency, median of %d, pick %d, memory read rate %.0f GB/s\n", opt.iters, opt.pick, gbps);
    printf("  %-28s %2s %9s %9s %9s %9s\n", "", "T", "s1a+1b ms", "s1c ms", "s2 ms", "total ms");
    for (const auto & t : timings) {
        printf("  %-28s %2d %9.3f %9.3f %9.3f %9.3f\n", strf("screen %s (%.0f MB)", screen_name(t.type), t.mb).c_str(), t.n_rows, t.ms[0], t.ms[1], t.ms[2], t.ms[3]);
        if (t.ms[0] < 0.9*t.mb/gbps) {
            report(false, "stage 1 is faster than its memory reads: the timing is not valid");
        }
    }
    for (const auto & b : base) {
        printf("  %-28s %2d %39.3f\n", strf("%s head, first %dK", head_name(h.type), n_short/1024).c_str(), b.first, b.second.first);
        printf("  %-28s %2d %39.3f\n", strf("%s head, all %dK", head_name(h.type), n_vocab/1000).c_str(), b.first, b.second.second);
    }
    printf("  %-28s %2s %39.3f\n  %-28s %2s %39.3f\n", "read time, first 64K rows", "", floor_short, "read time, all rows", "", floor_full);
}

int main(int argc, char ** argv) {
    options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", arg.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if      (arg == "--head")         { opt.head_path  = next(); }
        else if (arg == "--basis")        { opt.basis_path = next(); }
        else if (arg == "--rows")         { opt.rows_path  = next(); }
        else if (arg == "--rank")         { opt.rank       = atoi(next()); }
        else if (arg == "--pick")         { opt.pick       = atoi(next()); }
        else if (arg == "--iters")        { opt.iters      = std::max(1, atoi(next())); }
        else if (arg == "--n-vocab")      { opt.n_vocab    = atoi(next()); }
        else if (arg == "--queries")      { opt.queries    = atoi(next()); }
        else if (arg == "--no-synthetic") { opt.synthetic  = false; }
        else {
            fprintf(stderr, "usage: %s [--head GGUF [--basis FILE | --rank N] [--rows FILE] [--queries N] [--pick N] [--iters N] [--n-vocab N]] [--no-synthetic]\n", argv[0]);
            return 2;
        }
    }
    if (opt.pick < 16 || opt.pick > DRAFT_HEAD_PCA_MAX_PICK || opt.rank < 256 || opt.rank > DRAFT_HEAD_PCA_MAX_RANK || opt.rank % 256 != 0) {
        fprintf(stderr, "--pick must be 16..512 and --rank 256, 512, 768 or 1024\n");
        return 2;
    }
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("%s, %d SMs\n", prop.name, prop.multiProcessorCount);

    std::mt19937 rng(42);
    if (opt.synthetic) {
        test_low_rank(20000, 2560, 768, rng);
        printf("stage 2 formats\n");
        for (const auto type : { DRAFT_HEAD_PCA_HEAD_Q4_K, DRAFT_HEAD_PCA_HEAD_Q6_K, DRAFT_HEAD_PCA_HEAD_Q8_0, DRAFT_HEAD_PCA_HEAD_F16 }) {
            test_rescore(type, 6656, rng);
            test_rescore(type, 256,  rng);
        }
        test_pick(rng);
    }
    if (opt.head_path != nullptr) {
        test_real_head(opt, rng);
    }
    printf("\n%s\n", g_failed == 0 ? "all checks passed" : strf("%d checks FAILED", g_failed).c_str());
    return g_failed == 0 ? 0 : 1;
}
