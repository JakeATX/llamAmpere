#include "amp_cal_cuda.h"

#ifdef GGML_USE_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace amp {

namespace {

static constexpr int64_t AMP_CAL_DEFAULT_TILE = 4096; // 4096*4096*4 B = 64 MiB VRAM cap!

static bool cu_ok(cudaError_t e, const char * where) {
    if (e == cudaSuccess) return true;
    fprintf(stderr, "[amp-cal-cuda] CUDA error at %s: %s\n", where, cudaGetErrorString(e));
    return false;
}

static bool cb_ok(cublasStatus_t s, const char * where) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    fprintf(stderr, "[amp-cal-cuda] cuBLAS error %d at %s\n", (int) s, where);
    return false;
}

// GPU kernel: accumulate per-expert routed squared activations (FP32 chunk delta) + exact token counts.
// Grid: (n_tok * n_top_k), Block: 256 threads striding across K.
static __global__ void k_amp_moe_diag_acc(
        const float * __restrict__ src1,
        const int32_t * __restrict__ ids,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        float * __restrict__ d_diag,
        uint32_t * __restrict__ d_counts) {
    const int64_t item = (int64_t) blockIdx.x;
    if (item >= n_tok * n_top_k) return;
    const int64_t tok = item / n_top_k;
    const int64_t rk  = item % n_top_k;

    const int32_t ex = ids[tok * ids_nb1_i + rk];
    if (ex < 0 || ex >= n_experts) return;

    if (threadIdx.x == 0) {
        atomicAdd(&d_counts[ex], 1u);
    }

    const int64_t i11 = rk % src1_ne1;
    const float * x = src1 + i11 * src1_nb1_f + tok * src1_nb2_f;
    float * dst = d_diag + (int64_t) ex * K;

    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        const float v = x[k];
        atomicAdd(&dst[k], v * v);
    }
}

// GPU kernel: gather routed token rows for a set of (tok, i11) pairs into contiguous [N_sel, K].
static __global__ void k_amp_gather_rows(
        const float * __restrict__ src1,
        const int32_t * __restrict__ pair_tok,
        const int32_t * __restrict__ pair_i11,
        int64_t K,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_sel,
        float * __restrict__ dst) {
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= n_sel) return;
    const int64_t tok = (int64_t) pair_tok[row];
    const int64_t i11 = (int64_t) pair_i11[row];
    const float * x = src1 + i11 * src1_nb1_f + tok * src1_nb2_f;
    float * y = dst + row * K;
    for (int64_t k = (int64_t) threadIdx.x; k < K; k += (int64_t) blockDim.x) {
        y[k] = x[k];
    }
}

} // namespace

AmpCalCudaCtx::~AmpCalCudaCtx() {
    destroy();
}

bool AmpCalCudaCtx::init(int device_id, std::string * err) {
    destroy();
    int cur_dev = 0;
    if (device_id >= 0) {
        if (cudaSetDevice(device_id) != cudaSuccess) {
            if (err) *err = "cudaSetDevice failed for device " + std::to_string(device_id);
            return false;
        }
        cur_dev = device_id;
    } else {
        if (cudaGetDevice(&cur_dev) != cudaSuccess) {
            if (err) *err = "no CUDA device available";
            return false;
        }
    }
    device_id_ = cur_dev;

    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "cublasCreate failed";
        return false;
    }
    // Exact IEEE FP32 accumulation (no TF32 truncation) for high-dynamic-range outlier Hessians.
    cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH);
    cublas_handle_ = reinterpret_cast<void *>(h);
    ready_ = true;
    return true;
}

void AmpCalCudaCtx::destroy() {
    if (d_x_scratch_)   { cudaFree(d_x_scratch_);       d_x_scratch_ = nullptr;   d_x_cap_ = 0; }
    if (d_tile_)        { cudaFree(d_tile_);            d_tile_ = nullptr;        d_tile_cap_ = 0; }
    if (h_tile_pinned_) { cudaFreeHost(h_tile_pinned_); h_tile_pinned_ = nullptr; h_tile_cap_ = 0; }
    if (d_ids_scratch_) { cudaFree(d_ids_scratch_);     d_ids_scratch_ = nullptr; d_ids_cap_ = 0; }
    if (d_moe_diag_)    { cudaFree(d_moe_diag_);        d_moe_diag_ = nullptr;    d_moe_diag_cap_ = 0; }
    if (d_moe_cnt_)     { cudaFree(d_moe_cnt_);         d_moe_cnt_ = nullptr;     d_moe_cnt_cap_ = 0; }
    if (cublas_handle_) {
        cublasDestroy(reinterpret_cast<cublasHandle_t>(cublas_handle_));
        cublas_handle_ = nullptr;
    }
    ready_ = false;
}

bool AmpCalCudaCtx::ensure_x_scratch(size_t n_floats) {
    if (n_floats <= d_x_cap_) return true;
    if (d_x_scratch_) { cudaFree(d_x_scratch_); d_x_scratch_ = nullptr; d_x_cap_ = 0; }
    if (!cu_ok(cudaMalloc(&d_x_scratch_, n_floats * sizeof(float)), "malloc d_x_scratch")) return false;
    d_x_cap_ = n_floats;
    return true;
}

bool AmpCalCudaCtx::ensure_tile_scratch(size_t n_floats) {
    if (n_floats <= d_tile_cap_ && n_floats <= h_tile_cap_) return true;
    if (d_tile_)        { cudaFree(d_tile_);            d_tile_ = nullptr;        d_tile_cap_ = 0; }
    if (h_tile_pinned_) { cudaFreeHost(h_tile_pinned_); h_tile_pinned_ = nullptr; h_tile_cap_ = 0; }
    if (!cu_ok(cudaMalloc(&d_tile_, n_floats * sizeof(float)), "malloc d_tile")) return false;
    if (!cu_ok(cudaMallocHost(&h_tile_pinned_, n_floats * sizeof(float)), "mallocHost h_tile_pinned")) {
        cudaFree(d_tile_); d_tile_ = nullptr;
        return false;
    }
    d_tile_cap_ = n_floats;
    h_tile_cap_ = n_floats;
    return true;
}

bool AmpCalCudaCtx::ensure_ids_scratch(size_t n_ints) {
    if (n_ints <= d_ids_cap_) return true;
    if (d_ids_scratch_) { cudaFree(d_ids_scratch_); d_ids_scratch_ = nullptr; d_ids_cap_ = 0; }
    if (!cu_ok(cudaMalloc(&d_ids_scratch_, n_ints * sizeof(int32_t)), "malloc d_ids_scratch")) return false;
    d_ids_cap_ = n_ints;
    return true;
}

bool AmpCalCudaCtx::ensure_moe_diag_scratch(size_t n_experts, size_t K) {
    const size_t need_d = n_experts * K;
    if (need_d > d_moe_diag_cap_) {
        if (d_moe_diag_) { cudaFree(d_moe_diag_); d_moe_diag_ = nullptr; d_moe_diag_cap_ = 0; }
        if (!cu_ok(cudaMalloc(&d_moe_diag_, need_d * sizeof(float)), "malloc d_moe_diag")) return false;
        d_moe_diag_cap_ = need_d;
    }
    if (n_experts > d_moe_cnt_cap_) {
        if (d_moe_cnt_) { cudaFree(d_moe_cnt_); d_moe_cnt_ = nullptr; d_moe_cnt_cap_ = 0; }
        if (!cu_ok(cudaMalloc(&d_moe_cnt_, n_experts * sizeof(uint32_t)), "malloc d_moe_cnt")) return false;
        d_moe_cnt_cap_ = n_experts;
    }
    return true;
}

bool AmpCalCudaCtx::accumulate_syrk_upper(
        const float * X_ptr,
        bool is_device_ptr,
        int64_t K,
        int64_t N_tok,
        int64_t lda,
        double * H_triu_acc_f64,
        double * diag_acc_f64,
        int64_t tile_size_override) {
    if (!ready_ || !X_ptr || !H_triu_acc_f64 || K <= 0 || N_tok <= 0 || lda < K) return false;
    auto handle = reinterpret_cast<cublasHandle_t>(cublas_handle_);

    // Ensure X is on GPU (zero copy when src1->data is already on GPU!).
    const float * d_X = X_ptr;
    int64_t eff_lda = lda;
    if (!is_device_ptr) {
        const size_t n_f = (size_t) N_tok * (size_t) K;
        if (!ensure_x_scratch(n_f)) return false;
        if (lda == K) {
            if (!cu_ok(cudaMemcpy(d_x_scratch_, X_ptr, n_f * sizeof(float), cudaMemcpyHostToDevice), "H2D X")) return false;
        } else {
            if (!cu_ok(cudaMemcpy2D(
                    d_x_scratch_, (size_t) K * sizeof(float),
                    X_ptr, (size_t) lda * sizeof(float),
                    (size_t) K * sizeof(float), (size_t) N_tok,
                    cudaMemcpyHostToDevice), "H2D2D X")) {
                return false;
            }
        }
        d_X = d_x_scratch_;
        eff_lda = K;
    }

    const int64_t T = (tile_size_override > 0) ? tile_size_override : std::min<int64_t>(K, AMP_CAL_DEFAULT_TILE);
    if (!ensure_tile_scratch((size_t) T * (size_t) T)) return false;

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // Precompute row offsets into row-major upper triangle: row r starts at r*K - r*(r-1)/2.
    auto triu_row_off = [&](int64_t r) -> size_t {
        return (size_t) r * (size_t) K - (size_t) r * (size_t) (r - 1) / 2u;
    };

    // Remember column-major cuBLAS layout:
    //   X (row-major [N_tok, K], row stride eff_lda) == column-major matrix A of shape [K, N_tok] with lda = eff_lda.
    //   Therefore A * A^T = sum_t x_t x_t^T (symmetric [K, K]).
    //   For diagonal tile [r0..r0+mr):
    //     cublasSsyrk(CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, mr, N_tok, 1, d_X + r0, eff_lda, 0, d_tile, mr)
    //     writes column-major lower triangle (i >= j), i.e., d_tile[j * mr + i] = H[r0 + i, r0 + j] for i >= j.
    //     By symmetry H[r0 + j, r0 + i] == H[r0 + i, r0 + j], so scanning row j (j <= i) reads contiguous memory!
    //   For off-diagonal upper tile r0 < c0 (rows [r0..r0+mr), cols [c0..c0+mc)):
    //     We want block B_rowmajor[dr, dc] = H[r0 + dr, c0 + dc] = (A_c * A_r^T)^T in col-major:
    //     C_colmajor[mc, mr] = A_c[mc, N_tok] * A_r[mr, N_tok]^T -> C_colmajor[dc + dr * mc] = H[r0 + dr, c0 + dc]!
    //     That means C_colmajor is ALREADY row-major [mr, mc] with contiguous dc!!
    for (int64_t r0 = 0; r0 < K; r0 += T) {
        const int64_t mr = std::min<int64_t>(T, K - r0);

        // 1. Diagonal tile (r0, r0)
        if (!cb_ok(cublasSsyrk(
                handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                (int) mr, (int) N_tok,
                &alpha, d_X + r0, (int) eff_lda,
                &beta, d_tile_, (int) mr), "cublasSsyrk diag")) {
            return false;
        }
        const size_t diag_bytes = (size_t) mr * (size_t) mr * sizeof(float);
        if (!cu_ok(cudaMemcpy(h_tile_pinned_, d_tile_, diag_bytes, cudaMemcpyDeviceToHost), "D2H diag tile")) {
            return false;
        }
        for (int64_t dr = 0; dr < mr; ++dr) {
            const int64_t r = r0 + dr;
            double * dst_row = H_triu_acc_f64 + triu_row_off(r);
            // Column dr of column-major lower triangle holds entries [dr .. mr-1] contiguously!
            const float * src_col = h_tile_pinned_ + (size_t) dr * (size_t) mr + (size_t) dr;
            const int64_t len = mr - dr;
            if (diag_acc_f64) {
                diag_acc_f64[r] += (double) src_col[0];
            }
            for (int64_t k = 0; k < len; ++k) {
                dst_row[k] += (double) src_col[k];
            }
        }

        // 2. Off-diagonal upper tiles (r0, c0) for c0 > r0
        for (int64_t c0 = r0 + mr; c0 < K; c0 += T) {
            const int64_t mc = std::min<int64_t>(T, K - c0);
            // C_col[mc, mr] = A_c[mc, N_tok] * A_r[mr, N_tok]^T -> C_col[dr * mc + dc] = H[r0 + dr, c0 + dc]
            if (!cb_ok(cublasSgemm(
                    handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    (int) mc, (int) mr, (int) N_tok,
                    &alpha,
                    d_X + c0, (int) eff_lda,
                    d_X + r0, (int) eff_lda,
                    &beta,
                    d_tile_, (int) mc), "cublasSgemm offdiag")) {
                return false;
            }
            const size_t off_bytes = (size_t) mr * (size_t) mc * sizeof(float);
            if (!cu_ok(cudaMemcpy(h_tile_pinned_, d_tile_, off_bytes, cudaMemcpyDeviceToHost), "D2H offdiag tile")) {
                return false;
            }
            for (int64_t dr = 0; dr < mr; ++dr) {
                const int64_t r = r0 + dr;
                double * dst = H_triu_acc_f64 + triu_row_off(r) + (size_t) (c0 - r);
                const float * src = h_tile_pinned_ + (size_t) dr * (size_t) mc;
                for (int64_t dc = 0; dc < mc; ++dc) {
                    dst[dc] += (double) src[dc];
                }
            }
        }
    }

    return true;
}

bool AmpCalCudaCtx::accumulate_moe_diag(
        const float * src1_ptr,
        bool src1_is_dev,
        const int32_t * ids_ptr,
        bool ids_is_dev,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        double * diag_acc_f64,
        uint64_t * counts_acc) {
    if (!ready_ || !src1_ptr || !ids_ptr || !diag_acc_f64 || !counts_acc) return false;
    if (K <= 0 || src1_ne1 <= 0 || n_top_k <= 0 || n_tok <= 0 || n_experts <= 0) return false;

    if (!ensure_moe_diag_scratch((size_t) n_experts, (size_t) K)) return false;

    const float * d_src1 = src1_ptr;
    int64_t eff_nb1_f = src1_nb1_f;
    int64_t eff_nb2_f = src1_nb2_f;
    if (!src1_is_dev) {
        const size_t total_f = (size_t) n_tok * (size_t) src1_ne1 * (size_t) K;
        if (!ensure_x_scratch(total_f)) return false;
        // Pack host src1 contiguously [n_tok, src1_ne1, K] before single H2D copy.
        std::vector<float> tmp(total_f);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t i11 = 0; i11 < src1_ne1; ++i11) {
                std::memcpy(
                    tmp.data() + ((size_t) t * (size_t) src1_ne1 + (size_t) i11) * (size_t) K,
                    src1_ptr + i11 * src1_nb1_f + t * src1_nb2_f,
                    (size_t) K * sizeof(float));
            }
        }
        if (!cu_ok(cudaMemcpy(d_x_scratch_, tmp.data(), total_f * sizeof(float), cudaMemcpyHostToDevice), "H2D moe src1")) return false;
        d_src1 = d_x_scratch_;
        eff_nb1_f = K;
        eff_nb2_f = src1_ne1 * K;
    }

    const int32_t * d_ids = ids_ptr;
    int64_t eff_ids_nb1 = ids_nb1_i;
    if (!ids_is_dev) {
        const size_t n_i = (size_t) n_tok * (size_t) n_top_k;
        if (!ensure_ids_scratch(n_i)) return false;
        std::vector<int32_t> tmp_i(n_i);
        for (int64_t t = 0; t < n_tok; ++t) {
            std::memcpy(tmp_i.data() + (size_t) t * (size_t) n_top_k, ids_ptr + t * ids_nb1_i, (size_t) n_top_k * sizeof(int32_t));
        }
        if (!cu_ok(cudaMemcpy(d_ids_scratch_, tmp_i.data(), n_i * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D moe ids")) return false;
        d_ids = d_ids_scratch_;
        eff_ids_nb1 = n_top_k;
    }

    if (!cu_ok(cudaMemset(d_moe_diag_, 0, (size_t) n_experts * (size_t) K * sizeof(float)), "memset d_moe_diag") ||
        !cu_ok(cudaMemset(d_moe_cnt_, 0, (size_t) n_experts * sizeof(uint32_t)), "memset d_moe_cnt")) {
        return false;
    }

    const int64_t n_items = n_tok * n_top_k;
    k_amp_moe_diag_acc<<<(unsigned) n_items, 256>>>(
        d_src1, d_ids, K, src1_ne1, eff_nb1_f, eff_nb2_f,
        n_top_k, n_tok, eff_ids_nb1, n_experts,
        d_moe_diag_, d_moe_cnt_);
    if (!cu_ok(cudaGetLastError(), "k_amp_moe_diag_acc launch")) return false;

    std::vector<float> h_diag((size_t) n_experts * (size_t) K);
    std::vector<uint32_t> h_cnt((size_t) n_experts);
    if (!cu_ok(cudaMemcpy(h_diag.data(), d_moe_diag_, h_diag.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H moe diag") ||
        !cu_ok(cudaMemcpy(h_cnt.data(), d_moe_cnt_, h_cnt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H moe cnt")) {
        return false;
    }

    for (int64_t e = 0; e < n_experts; ++e) {
        counts_acc[e] += (uint64_t) h_cnt[(size_t) e];
        if (h_cnt[(size_t) e] == 0) continue;
        double * dst = diag_acc_f64 + (size_t) e * (size_t) K;
        const float * src = h_diag.data() + (size_t) e * (size_t) K;
        for (int64_t k = 0; k < K; ++k) {
            dst[k] += (double) src[k];
        }
    }
    return true;
}

bool AmpCalCudaCtx::accumulate_moe_small_k_full(
        const float * src1_ptr,
        bool src1_is_dev,
        const int32_t * ids_ptr,
        bool ids_is_dev,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        double * pooled_triu_acc_f64,
        double * expert_triu_acc_f64,
        uint64_t * counts_acc) {
    if (!ready_ || !src1_ptr || !ids_ptr || !pooled_triu_acc_f64 || !expert_triu_acc_f64 || !counts_acc) return false;
    if (K <= 0 || K > AMP_CAL_DEFAULT_TILE || n_tok <= 0 || n_top_k <= 0 || n_experts <= 0) return false;

    // Copy tiny ids tensor to host so we can bucket routed tokens cleanly per expert.
    std::vector<int32_t> h_ids((size_t) n_tok * (size_t) n_top_k);
    if (ids_is_dev) {
        if (ids_nb1_i == n_top_k) {
            if (!cu_ok(cudaMemcpy(h_ids.data(), ids_ptr, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H ids")) return false;
        } else {
            if (!cu_ok(cudaMemcpy2D(
                    h_ids.data(), (size_t) n_top_k * sizeof(int32_t),
                    ids_ptr, (size_t) ids_nb1_i * sizeof(int32_t),
                    (size_t) n_top_k * sizeof(int32_t), (size_t) n_tok,
                    cudaMemcpyDeviceToHost), "D2H2D ids")) {
                return false;
            }
        }
    } else {
        for (int64_t t = 0; t < n_tok; ++t) {
            std::memcpy(h_ids.data() + (size_t) t * (size_t) n_top_k, ids_ptr + t * ids_nb1_i, (size_t) n_top_k * sizeof(int32_t));
        }
    }

    // Bucket (tok, i11) pairs per expert.
    std::vector<std::vector<int32_t>> b_tok((size_t) n_experts);
    std::vector<std::vector<int32_t>> b_i11((size_t) n_experts);
    int64_t total_pairs = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t rk = 0; rk < n_top_k; ++rk) {
            const int32_t ex = h_ids[(size_t) t * (size_t) n_top_k + (size_t) rk];
            if (ex < 0 || ex >= n_experts) continue;
            b_tok[(size_t) ex].push_back((int32_t) t);
            b_i11[(size_t) ex].push_back((int32_t) (rk % src1_ne1));
            ++total_pairs;
        }
    }
    if (total_pairs == 0) return true;

    // Flatten pairs ordered by expert so a single gather populates contiguous per-expert slices in d_x_scratch_!
    std::vector<int32_t> flat_tok;
    std::vector<int32_t> flat_i11;
    flat_tok.reserve((size_t) total_pairs);
    flat_i11.reserve((size_t) total_pairs);
    std::vector<int64_t> exp_off((size_t) n_experts + 1u, 0);
    for (int64_t e = 0; e < n_experts; ++e) {
        exp_off[(size_t) e] = (int64_t) flat_tok.size();
        flat_tok.insert(flat_tok.end(), b_tok[(size_t) e].begin(), b_tok[(size_t) e].end());
        flat_i11.insert(flat_i11.end(), b_i11[(size_t) e].begin(), b_i11[(size_t) e].end());
    }
    exp_off[(size_t) n_experts] = (int64_t) flat_tok.size();

    if (!ensure_x_scratch((size_t) total_pairs * (size_t) K)) return false;

    if (src1_is_dev) {
        if (!ensure_ids_scratch((size_t) total_pairs * 2u)) return false;
        int32_t * d_ptok = d_ids_scratch_;
        int32_t * d_pi11 = d_ids_scratch_ + total_pairs;
        if (!cu_ok(cudaMemcpy(d_ptok, flat_tok.data(), (size_t) total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ptok") ||
            !cu_ok(cudaMemcpy(d_pi11, flat_i11.data(), (size_t) total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D pi11")) {
            return false;
        }
        k_amp_gather_rows<<<(unsigned) total_pairs, 256>>>(
            src1_ptr, d_ptok, d_pi11, K, src1_nb1_f, src1_nb2_f, total_pairs, d_x_scratch_);
        if (!cu_ok(cudaGetLastError(), "k_amp_gather_rows launch")) return false;
    } else {
        std::vector<float> h_gathered((size_t) total_pairs * (size_t) K);
        for (int64_t i = 0; i < total_pairs; ++i) {
            const int64_t tok = flat_tok[(size_t) i];
            const int64_t i11 = flat_i11[(size_t) i];
            std::memcpy(
                h_gathered.data() + (size_t) i * (size_t) K,
                src1_ptr + i11 * src1_nb1_f + tok * src1_nb2_f,
                (size_t) K * sizeof(float));
        }
        if (!cu_ok(cudaMemcpy(d_x_scratch_, h_gathered.data(), h_gathered.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D gathered moe")) {
            return false;
        }
    }

    // Now compute exact SYRK for each active expert and accumulate into both expert_triu and pooled_triu!
    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    if (!ensure_tile_scratch((size_t) K * (size_t) K)) return false;
    auto handle = reinterpret_cast<cublasHandle_t>(cublas_handle_);
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    for (int64_t e = 0; e < n_experts; ++e) {
        const int64_t n_e = exp_off[(size_t) e + 1u] - exp_off[(size_t) e];
        if (n_e <= 0) continue;
        counts_acc[e] += (uint64_t) n_e;

        const float * d_Xe = d_x_scratch_ + (size_t) exp_off[(size_t) e] * (size_t) K;
        if (!cb_ok(cublasSsyrk(
                handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                (int) K, (int) n_e,
                &alpha, d_Xe, (int) K,
                &beta, d_tile_, (int) K), "cublasSsyrk moe expert")) {
            return false;
        }
        if (!cu_ok(cudaMemcpy(h_tile_pinned_, d_tile_, (size_t) K * (size_t) K * sizeof(float), cudaMemcpyDeviceToHost), "D2H moe expert")) {
            return false;
        }

        double * e_dst = expert_triu_acc_f64 + (size_t) e * n_tri;
        size_t pos = 0;
        for (int64_t r = 0; r < K; ++r) {
            const float * src_col = h_tile_pinned_ + (size_t) r * (size_t) K + (size_t) r;
            const int64_t len = K - r;
            for (int64_t k = 0; k < len; ++k) {
                const double v = (double) src_col[k];
                e_dst[pos + (size_t) k] += v;
                pooled_triu_acc_f64[pos + (size_t) k] += v;
            }
            pos += (size_t) len;
        }
    }

    return true;
}

} // namespace amp

#endif // GGML_USE_CUDA
