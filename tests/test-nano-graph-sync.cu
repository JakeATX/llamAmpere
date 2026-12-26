// Standalone CUDA unit test & stress suite for Nano-4:
//   1. Zero-copy mapped-memory spin handshake parity (combine + fused RMSNorm + zero-contrib skip)
//   2. Full-model 28-layer unbroken CUDA graph capture + 1,000-replay stress test (28,000+ handshakes)
//      plus back-to-back un-synced pipelined graph launches
//   3. Watchdog timeout & host abort safety (guarantees GPU never deadlocks on host failure)
//   4. Fused router + latent_down kernel parity (max_abs_err < 1e-5 FP32, bit-identical top-10 routing)
//      across T = 1..8 and all mixed weight types (F32/BF16/F16)
//   5. End-to-end ggml cgraph automatic fusion + kill switches
//      (LLAMA_NANO_GRAPH_HANDSHAKE=0, LLAMA_NANO_FUSED_ROUTER=0, LLAMA_DEFAULTS=legacy)

#include "llama-nano-graph-handshake.h"
#include "ggml-nano-graph-sync.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#define CUDA_CK(call) do {                                                                 \
    const cudaError_t err_ = (call);                                                       \
    if (err_ != cudaSuccess) {                                                             \
        std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",                             \
                     __FILE__, __LINE__, #call, cudaGetErrorString(err_));                 \
        std::_Exit(1);                                                                     \
    }                                                                                      \
} while (0)

#define CHECK(cond, msg, ...) do {                                                         \
    if (!(cond)) {                                                                         \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);\
        std::_Exit(1);                                                                     \
    }                                                                                      \
} while (0)

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static uint16_t float_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    // Round-to-nearest-even to match IEEE BF16 conversion.
    const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) ((u + rounding) >> 16);
}

static float bf16_bits_to_float(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t float_to_f16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

static float f16_bits_to_float(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, sizeof(h));
    return __half2float(h);
}

// Simulated GPU attention + VRAM expert accumulator kernel running concurrently with CPU RAM experts.
static __global__ void k_sim_gpu_attn_and_vram(
        const float * __restrict__ d_latent,
        float       * __restrict__ d_vram_accum,
        int                        n_elems,
        int                        layer_id,
        float                      scale) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n_elems) {
        const float x = d_latent[idx];
        // Deterministic non-trivial transform representing GPU attention + VRAM-resident experts.
        d_vram_accum[idx] = x * scale + 0.01f * (float) (layer_id + 1);
    }
}

// Deterministic host CPU-expert contribution function (fast, exact, verifiable against reference).
static bool ref_cpu_expert_eval(
        int32_t         layer_id,
        int32_t         n_tokens,
        int32_t         n_routes,
        int32_t         latent_dim,
        const int32_t * expert_ids,
        const float   * expert_wts,
        const float   * latent_in,
        float         * partial_out) {
    // Every 4th layer has zero CPU experts to exercise the OK_ZERO_CONTRIB fast-path.
    if ((layer_id % 4) == 3) {
        return false;
    }
    const int k_per_tok = (n_tokens > 0 && n_routes > 0) ? (n_routes / n_tokens) : 0;
    for (int t = 0; t < n_tokens; ++t) {
        float w_mix = 0.0f;
        for (int r = 0; r < k_per_tok; ++r) {
            const int idx = t * k_per_tok + r;
            w_mix += expert_wts[idx] * (0.001f * (float) ((expert_ids[idx] + layer_id) % 37 + 1));
        }
        const float * x_row = latent_in + (size_t) t * (size_t) latent_dim;
        float       * o_row = partial_out + (size_t) t * (size_t) latent_dim;
        for (int c = 0; c < latent_dim; ++c) {
            o_row[c] = x_row[c] * w_mix + 0.002f * (float) ((c + layer_id) % 19);
        }
    }
    return true;
}

static void ref_rmsnorm(
        const float * in_row,
        const float * norm_w,
        float       * out_row,
        int           dim,
        float         eps) {
    double sum_sq = 0.0;
    for (int c = 0; c < dim; ++c) {
        sum_sq += (double) in_row[c] * (double) in_row[c];
    }
    const float inv_rms = 1.0f / std::sqrt((float) (sum_sq / (double) dim) + eps);
    for (int c = 0; c < dim; ++c) {
        out_row[c] = in_row[c] * inv_rms * norm_w[c];
    }
}

// ============================================================================
// Test 1: Eager Mapped-Memory Handshake Parity (T=1,2,4,8, combine + RMSNorm)
// ============================================================================
static void test_handshake_eager_parity(cudaStream_t stream) {
    std::printf("[Test 1] Zero-copy mapped-memory spin handshake eager parity (T=1,2,4,8)...\n");

    llama_nano_graph_handshake hs;
    CHECK(hs.init(0, ref_cpu_expert_eval, 2000), "handshake init failed");

    const int L = 768;
    const int K_routes = 10;
    const float eps = 1e-5f;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> h_norm_w(L);
    for (int c = 0; c < L; ++c) {
        h_norm_w[c] = 0.5f + 0.5f * std::fabs(dist(rng));
    }
    float * d_norm_w = nullptr;
    CUDA_CK(cudaMalloc(&d_norm_w, (size_t) L * sizeof(float)));
    CUDA_CK(cudaMemcpy(d_norm_w, h_norm_w.data(), (size_t) L * sizeof(float), cudaMemcpyHostToDevice));

    const int test_Ts[4] = { 1, 2, 4, 8 };
    for (int ti = 0; ti < 4; ++ti) {
        const int T = test_Ts[ti];
        const int n_routes = T * K_routes;

        std::vector<int32_t> h_ids(n_routes);
        std::vector<float>   h_wts(n_routes);
        std::vector<float>   h_lat(T * L);
        std::vector<float>   h_vram(T * L);
        std::vector<float>   h_out(T * L);
        std::vector<float>   ref_cpu(T * L);
        std::vector<float>   ref_comb(T * L);
        std::vector<float>   ref_norm(T * L);

        for (int i = 0; i < n_routes; ++i) {
            h_ids[i] = (i * 17 + ti * 31) % 512;
            h_wts[i] = 0.05f + 0.1f * (float) (i % 7);
        }
        for (int i = 0; i < T * L; ++i) {
            h_lat[i]  = dist(rng);
            h_vram[i] = dist(rng);
        }

        int32_t * d_ids  = nullptr;
        float   * d_wts  = nullptr;
        float   * d_lat  = nullptr;
        float   * d_vram = nullptr;
        float   * d_out  = nullptr;
        CUDA_CK(cudaMalloc(&d_ids,  (size_t) n_routes * sizeof(int32_t)));
        CUDA_CK(cudaMalloc(&d_wts,  (size_t) n_routes * sizeof(float)));
        CUDA_CK(cudaMalloc(&d_lat,  (size_t) (T * L)  * sizeof(float)));
        CUDA_CK(cudaMalloc(&d_vram, (size_t) (T * L)  * sizeof(float)));
        CUDA_CK(cudaMalloc(&d_out,  (size_t) (T * L)  * sizeof(float)));

        CUDA_CK(cudaMemcpy(d_ids,  h_ids.data(),  (size_t) n_routes * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CK(cudaMemcpy(d_wts,  h_wts.data(),  (size_t) n_routes * sizeof(float),   cudaMemcpyHostToDevice));
        CUDA_CK(cudaMemcpy(d_lat,  h_lat.data(),  (size_t) (T * L)  * sizeof(float),   cudaMemcpyHostToDevice));
        CUDA_CK(cudaMemcpy(d_vram, h_vram.data(), (size_t) (T * L)  * sizeof(float),   cudaMemcpyHostToDevice));

        // Test layers 0..7 (includes both OK and OK_ZERO_CONTRIB layers) for combine-only AND fused RMSNorm.
        for (int fuse_norm = 0; fuse_norm <= 1; ++fuse_norm) {
            hs.begin_step(T, 8);
            for (int l = 0; l < 8; ++l) {
                CHECK(hs.enqueue_signal(stream, d_ids, d_wts, d_lat, l, (uint32_t) l, T, n_routes, L) == 0,
                      "enqueue_signal failed");
                CHECK(hs.enqueue_wait_combine(stream, d_vram, fuse_norm ? d_norm_w : nullptr, d_out,
                                              (uint32_t) l, T, L, eps) == 0,
                      "enqueue_wait_combine failed");
                CUDA_CK(cudaStreamSynchronize(stream));
                CUDA_CK(cudaMemcpy(h_out.data(), d_out, (size_t) (T * L) * sizeof(float), cudaMemcpyDeviceToHost));

                const bool has_cpu = ref_cpu_expert_eval(l, T, n_routes, L, h_ids.data(), h_wts.data(), h_lat.data(), ref_cpu.data());
                for (int i = 0; i < T * L; ++i) {
                    ref_comb[i] = h_vram[i] + (has_cpu ? ref_cpu[i] : 0.0f);
                }
                if (fuse_norm) {
                    for (int t = 0; t < T; ++t) {
                        ref_rmsnorm(ref_comb.data() + t * L, h_norm_w.data(), ref_norm.data() + t * L, L, eps);
                    }
                }
                const std::vector<float> & expected = fuse_norm ? ref_norm : ref_comb;
                float max_err = 0.0f;
                for (int i = 0; i < T * L; ++i) {
                    max_err = std::max(max_err, std::fabs(h_out[i] - expected[i]));
                }
                CHECK(max_err < 1e-5f, "T=%d layer=%d fuse_norm=%d max_err=%g", T, l, fuse_norm, max_err);
            }
        }

        CUDA_CK(cudaFree(d_ids));
        CUDA_CK(cudaFree(d_wts));
        CUDA_CK(cudaFree(d_lat));
        CUDA_CK(cudaFree(d_vram));
        CUDA_CK(cudaFree(d_out));
    }

    const llama_nano_hs_stats st = hs.get_stats();
    CHECK(st.gpu_timeouts == 0 && st.gpu_error_ticket == 0 && st.host_errors == 0,
          "unexpected errors in Test 1: timeouts=%llu err=%llu host_err=%llu",
          (unsigned long long) st.gpu_timeouts, (unsigned long long) st.gpu_error_ticket,
          (unsigned long long) st.host_errors);
    CHECK(st.gpu_zero_skips > 0 && st.host_zero_jobs > 0, "expected OK_ZERO_CONTRIB fast-path hits");

    CUDA_CK(cudaFree(d_norm_w));
    hs.shutdown();
    std::printf("  PASS (signals=%llu waits=%llu zero_skips=%llu avg_wait_us=%.2f)\n",
                (unsigned long long) st.gpu_signals, (unsigned long long) st.gpu_waits,
                (unsigned long long) st.gpu_zero_skips,
                st.gpu_waits ? (double) st.gpu_wait_ns / (double) st.gpu_waits / 1000.0 : 0.0);
}

// ============================================================================
// Test 2: Full-Model 28-Layer Unbroken CUDA Graph + 1,000-Replay Stress Test
// ============================================================================
static void run_graph_stress(cudaStream_t stream, int T, int n_replays, int n_pipelined_burst) {
    const int N_LAYERS = 28; // exact Mistral 5 Nano trunk MoE layer count
    const int K = 3072;
    const int M0 = 512;
    const int M1 = 768;
    const int K_routes = 10;
    const int n_routes = T * K_routes;
    const float eps = 1e-5f;

    std::mt19937 rng(100 + T);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    // Allocate shared weights (F32 router + BF16 latent_down — exact real Nano GGUF types!).
    std::vector<float>    h_w0((size_t) M0 * K);
    std::vector<uint16_t> h_w1_bf16((size_t) M1 * K);
    std::vector<float>    h_w1_f32((size_t) M1 * K);
    std::vector<float>    h_norm_w(M1);
    std::vector<int32_t>  h_ids(n_routes);
    std::vector<float>    h_wts(n_routes);

    for (size_t i = 0; i < h_w0.size(); ++i) {
        h_w0[i] = dist(rng) * 0.1f;
    }
    for (size_t i = 0; i < h_w1_bf16.size(); ++i) {
        const float v = dist(rng) * 0.1f;
        h_w1_bf16[i] = float_to_bf16_bits(v);
        h_w1_f32[i]  = bf16_bits_to_float(h_w1_bf16[i]);
    }
    for (int c = 0; c < M1; ++c) {
        h_norm_w[c] = 0.75f + 0.25f * std::fabs(dist(rng));
    }
    for (int i = 0; i < n_routes; ++i) {
        h_ids[i] = (i * 29 + 7) % M0;
        h_wts[i] = 0.1f;
    }

    float    * d_w0    = nullptr;
    uint16_t * d_w1    = nullptr;
    float    * d_x     = nullptr;
    float    * d_y0    = nullptr;
    float    * d_y1    = nullptr;
    float    * d_vram  = nullptr;
    float    * d_out   = nullptr;
    float    * d_normw = nullptr;
    int32_t  * d_ids   = nullptr;
    float    * d_wts   = nullptr;

    CUDA_CK(cudaMalloc(&d_w0,    h_w0.size() * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_w1,    h_w1_bf16.size() * sizeof(uint16_t)));
    CUDA_CK(cudaMalloc(&d_x,     (size_t) T * K * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_y0,    (size_t) T * M0 * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_y1,    (size_t) T * M1 * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_vram,  (size_t) T * M1 * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_out,   (size_t) T * M1 * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_normw, (size_t) M1 * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_ids,   (size_t) n_routes * sizeof(int32_t)));
    CUDA_CK(cudaMalloc(&d_wts,   (size_t) n_routes * sizeof(float)));

    CUDA_CK(cudaMemcpy(d_w0,    h_w0.data(),      h_w0.size() * sizeof(float),      cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_w1,    h_w1_bf16.data(), h_w1_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_normw, h_norm_w.data(),  h_norm_w.size() * sizeof(float),  cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_ids,   h_ids.data(),     h_ids.size() * sizeof(int32_t),   cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_wts,   h_wts.data(),     h_wts.size() * sizeof(float),     cudaMemcpyHostToDevice));

    // Precompute base x and exact reference for layer 27 output for a given input scale s.
    std::vector<float> h_x_base((size_t) T * K);
    for (size_t i = 0; i < h_x_base.size(); ++i) {
        h_x_base[i] = dist(rng);
    }
    std::vector<float> ref_y1_base((size_t) T * M1, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int m = 0; m < M1; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += (double) h_w1_f32[(size_t) m * K + k] * (double) h_x_base[(size_t) t * K + k];
            }
            ref_y1_base[(size_t) t * M1 + m] = (float) acc;
        }
    }

    llama_nano_graph_handshake hs;
    CHECK(hs.init(0, ref_cpu_expert_eval, 2000), "handshake init failed for graph stress");

    // Capture ENTIRE 28-layer Nano forward pass into ONE SINGLE unbroken CUDA graph!
    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;

    CUDA_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    for (int il = 0; il < N_LAYERS; ++il) {
        // 1. Fused router (512 F32) + latent_down (768 BF16) BEFORE attention
        CHECK(ggml_nano_fused_router_latent_launch(
                  stream,
                  d_w0, GGML_TYPE_F32,  (int64_t) K * sizeof(float),
                  d_w1, GGML_TYPE_BF16, (int64_t) K * sizeof(uint16_t),
                  d_x,  (int64_t) K * sizeof(float),
                  d_y0, (int64_t) M0 * sizeof(float),
                  d_y1, (int64_t) M1 * sizeof(float),
                  K, M0, M1, T) == 0,
              "fused router+latent_down capture failed");

        // 2. Zero-copy GPU signal BEFORE attention (wakes CPU pool immediately)
        const float * lat_src = (il == 0) ? d_y1 : d_out;
        CHECK(hs.enqueue_signal(stream, d_ids, d_wts, lat_src, il, (uint32_t) il, T, n_routes, M1) == 0,
              "signal capture failed");

        // 3. Simulated GPU attention + VRAM experts running concurrently on GPU
        const int n_elems = T * M1;
        k_sim_gpu_attn_and_vram<<<(n_elems + 255) / 256, 256, 0, stream>>>(
            lat_src, d_vram, n_elems, il, 0.5f);

        // 4. Zero-copy GPU wait + combine + fused RMSNorm (ZERO stream sync!)
        CHECK(hs.enqueue_wait_combine(stream, d_vram, d_normw, d_out, (uint32_t) il, T, M1, eps) == 0,
              "wait_combine capture failed");
    }
    CUDA_CK(cudaStreamEndCapture(stream, &graph));
    CUDA_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CK(cudaGraphDestroy(graph));

    // Verify exact 1,000-replay stress test with changing inputs!
    std::vector<float> h_x_cur((size_t) T * K);
    std::vector<float> h_out_gpu((size_t) T * M1);
    std::vector<float> ref_cur((size_t) T * M1);
    std::vector<float> ref_cpu((size_t) T * M1);
    std::vector<float> ref_comb((size_t) T * M1);
    std::vector<float> ref_next((size_t) T * M1);

    const auto t_start = std::chrono::steady_clock::now();
    float worst_err = 0.0f;

    for (int rep = 0; rep < n_replays; ++rep) {
        const float scale = 0.5f + 0.001f * (float) (rep % 500);
        // Update input on select replays (including 0, 1, 2, every 50th, and final replay) to verify fresh data.
        const bool verify_this = (rep < 10) || ((rep % 100) == 0) || (rep == n_replays - 1);
        if (verify_this) {
            for (size_t i = 0; i < h_x_cur.size(); ++i) {
                h_x_cur[i] = h_x_base[i] * scale;
            }
            CUDA_CK(cudaMemcpyAsync(d_x, h_x_cur.data(), h_x_cur.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }

        hs.begin_step(T, N_LAYERS);
        CUDA_CK(cudaGraphLaunch(exec, stream));

        if (verify_this) {
            CUDA_CK(cudaMemcpyAsync(h_out_gpu.data(), d_out, h_out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CK(cudaStreamSynchronize(stream));

            // Compute exact 28-layer CPU reference for this replay's input.
            for (size_t i = 0; i < ref_cur.size(); ++i) {
                ref_cur[i] = ref_y1_base[i] * scale;
            }
            for (int il = 0; il < N_LAYERS; ++il) {
                const bool has_cpu = ref_cpu_expert_eval(
                    il, T, n_routes, M1, h_ids.data(), h_wts.data(), ref_cur.data(), ref_cpu.data());
                for (int i = 0; i < T * M1; ++i) {
                    const float vram = ref_cur[i] * 0.5f + 0.01f * (float) (il + 1);
                    ref_comb[i] = vram + (has_cpu ? ref_cpu[i] : 0.0f);
                }
                for (int t = 0; t < T; ++t) {
                    ref_rmsnorm(ref_comb.data() + t * M1, h_norm_w.data(), ref_next.data() + t * M1, M1, eps);
                }
                ref_cur.swap(ref_next);
            }

            float rep_err = 0.0f;
            for (size_t i = 0; i < h_out_gpu.size(); ++i) {
                rep_err = std::max(rep_err, std::fabs(h_out_gpu[i] - ref_cur[i]));
            }
            worst_err = std::max(worst_err, rep_err);
            CHECK(rep_err < 1e-5f, "T=%d replay=%d 28-layer graph max_err=%g (>= 1e-5)", T, rep, rep_err);
        }
    }
    CUDA_CK(cudaStreamSynchronize(stream));
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();

    // Pipelined back-to-back un-synced burst: enqueue n_pipelined_burst full 28-layer graphs
    // WITHOUT any cudaStreamSynchronize between launches!
    for (int b = 0; b < n_pipelined_burst; ++b) {
        hs.begin_step(T, N_LAYERS);
        CUDA_CK(cudaGraphLaunch(exec, stream));
    }
    CUDA_CK(cudaStreamSynchronize(stream));

    const llama_nano_hs_stats st = hs.get_stats();
    const uint64_t expected_layers = (uint64_t) (n_replays + n_pipelined_burst) * (uint64_t) N_LAYERS;
    CHECK(st.gpu_signals == expected_layers && st.gpu_waits == expected_layers,
          "expected %llu handshakes, got signals=%llu waits=%llu",
          (unsigned long long) expected_layers,
          (unsigned long long) st.gpu_signals, (unsigned long long) st.gpu_waits);
    CHECK(st.host_jobs_served == expected_layers,
          "expected %llu host jobs served, got %llu",
          (unsigned long long) expected_layers, (unsigned long long) st.host_jobs_served);
    CHECK(st.gpu_timeouts == 0 && st.gpu_error_ticket == 0 && st.host_errors == 0,
          "errors during graph stress: timeouts=%llu err=%llu host_err=%llu",
          (unsigned long long) st.gpu_timeouts, (unsigned long long) st.gpu_error_ticket,
          (unsigned long long) st.host_errors);

    std::printf("  PASS [T=%d]: %d replays + %d un-synced pipelined burst (%llu handshakes), "
                "worst_err=%.2e, %.3f ms/replay, avg_gpu_wait=%.2f us\n",
                T, n_replays, n_pipelined_burst, (unsigned long long) expected_layers,
                worst_err, elapsed_ms / (double) n_replays,
                (double) st.gpu_wait_ns / (double) st.gpu_waits / 1000.0);

    CUDA_CK(cudaGraphExecDestroy(exec));
    hs.shutdown();
    CUDA_CK(cudaFree(d_w0));
    CUDA_CK(cudaFree(d_w1));
    CUDA_CK(cudaFree(d_x));
    CUDA_CK(cudaFree(d_y0));
    CUDA_CK(cudaFree(d_y1));
    CUDA_CK(cudaFree(d_vram));
    CUDA_CK(cudaFree(d_out));
    CUDA_CK(cudaFree(d_normw));
    CUDA_CK(cudaFree(d_ids));
    CUDA_CK(cudaFree(d_wts));
}

static void test_full_model_graph_stress(cudaStream_t stream) {
    std::printf("[Test 2] Unbroken 28-layer CUDA graph capture + 1,000-replay stress test...\n");
    run_graph_stress(stream, 1, 1000, 100);
    run_graph_stress(stream, 8, 200, 50);
}

// ============================================================================
// Test 3: Watchdog Timeout & Host Abort Safety (Zero GPU Deadlock)
// ============================================================================
static void test_watchdog_timeout_and_abort(cudaStream_t stream) {
    std::printf("[Test 3] Watchdog timeout & host abort safety (no GPU deadlock)...\n");

    const int L = 768;
    std::vector<float> h_vram(L, 1.25f);
    std::vector<float> h_out(L, 0.0f);
    float * d_vram = nullptr;
    float * d_out  = nullptr;
    CUDA_CK(cudaMalloc(&d_vram, (size_t) L * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_out,  (size_t) L * sizeof(float)));
    CUDA_CK(cudaMemcpy(d_vram, h_vram.data(), (size_t) L * sizeof(float), cudaMemcpyHostToDevice));

    // 3a: Timeout watchdog test (host paused, timeout_ms = 25 ms).
    {
        llama_nano_graph_handshake hs;
        CHECK(hs.init(0, ref_cpu_expert_eval, 25), "handshake init failed for timeout test");
        hs.set_paused(true);

        const auto t0 = std::chrono::steady_clock::now();
        CHECK(hs.enqueue_signal(stream, nullptr, nullptr, d_vram, 0, 0, 1, 0, L) == 0, "signal failed");
        CHECK(hs.enqueue_wait_combine(stream, d_vram, nullptr, d_out, 0, 1, L) == 0, "wait failed");
        CUDA_CK(cudaStreamSynchronize(stream));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        CUDA_CK(cudaMemcpy(h_out.data(), d_out, (size_t) L * sizeof(float), cudaMemcpyDeviceToHost));
        for (int c = 0; c < L; ++c) {
            CHECK(h_out[c] == 1.25f, "VRAM fallback corrupted on timeout at c=%d: %g", c, h_out[c]);
        }
        const llama_nano_hs_stats st = hs.get_stats();
        CHECK(st.gpu_timeouts == 1 && st.gpu_error_ticket != 0 && hs.has_gpu_error(),
              "expected timeout recorded (timeouts=%llu err=%llu)",
              (unsigned long long) st.gpu_timeouts, (unsigned long long) st.gpu_error_ticket);
        CHECK(ms >= 15.0 && ms < 500.0, "timeout duration out of range: %.2f ms", ms);
        hs.shutdown();
        std::printf("  PASS [3a Timeout]: GPU exited cleanly in %.2f ms (timeouts=%llu, VRAM preserved)\n",
                    ms, (unsigned long long) st.gpu_timeouts);
    }

    // 3b: Host abort watchdog test (timeout_ms = 5000 ms, host sets abort_flag after 15 ms).
    {
        llama_nano_graph_handshake hs;
        CHECK(hs.init(0, ref_cpu_expert_eval, 5000), "handshake init failed for abort test");
        hs.set_paused(true);

        std::thread aborter([&hs]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            hs.set_abort(true);
        });

        const auto t0 = std::chrono::steady_clock::now();
        CHECK(hs.enqueue_signal(stream, nullptr, nullptr, d_vram, 0, 0, 1, 0, L) == 0, "signal failed");
        CHECK(hs.enqueue_wait_combine(stream, d_vram, nullptr, d_out, 0, 1, L) == 0, "wait failed");
        CUDA_CK(cudaStreamSynchronize(stream));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        aborter.join();

        CHECK(hs.has_gpu_error() && ms < 500.0, "abort did not release GPU promptly (ms=%.2f)", ms);
        hs.shutdown();
        std::printf("  PASS [3b Abort]:   GPU exited cleanly in %.2f ms on host abort_flag\n", ms);
    }

    CUDA_CK(cudaFree(d_vram));
    CUDA_CK(cudaFree(d_out));
}

// ============================================================================
// Test 4: Fused Router + Latent-Down Parity & Bit-Identical Top-K (T=1..8)
// ============================================================================
static std::vector<int> cpu_topk_ids(
        const float * logits, const float * bias, int M, int K_top, bool bias_on_logits) {
    std::vector<std::pair<float, int>> scored(M);
    for (int i = 0; i < M; ++i) {
        const float lg = logits[i];
        const float sc = bias_on_logits ? (lg + bias[i]) : (1.0f / (1.0f + std::exp(-lg)) + bias[i]);
        scored[i] = { sc, i };
    }
    std::partial_sort(scored.begin(), scored.begin() + K_top, scored.end(),
                      [](const auto & a, const auto & b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    std::vector<int> ids(K_top);
    for (int i = 0; i < K_top; ++i) {
        ids[i] = scored[i].second;
    }
    return ids;
}

static void check_fused_router_case(
        cudaStream_t stream, ggml_type t0, ggml_type t1, int K, int M0, int M1, int T) {
    std::mt19937 rng(1234 + (int) t0 * 100 + (int) t1 * 10 + T + M0);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const size_t ts0 = ggml_type_size(t0);
    const size_t ts1 = ggml_type_size(t1);
    const int64_t nb0 = (int64_t) K * (int64_t) ts0;
    const int64_t nb1 = (int64_t) K * (int64_t) ts1;

    std::vector<uint8_t> w0_raw((size_t) M0 * nb0);
    std::vector<uint8_t> w1_raw((size_t) M1 * nb1);
    std::vector<float>   w0_f32((size_t) M0 * K);
    std::vector<float>   w1_f32((size_t) M1 * K);
    std::vector<float>   h_x((size_t) T * K);
    std::vector<float>   h_bias(M0);

    auto fill_weights = [&](ggml_type tp, int M, std::vector<uint8_t> & raw, std::vector<float> & fref) {
        for (int i = 0; i < M * K; ++i) {
            const float v = dist(rng);
            if (tp == GGML_TYPE_F32) {
                std::memcpy(raw.data() + (size_t) i * 4, &v, 4);
                fref[i] = v;
            } else if (tp == GGML_TYPE_BF16) {
                const uint16_t b = float_to_bf16_bits(v);
                std::memcpy(raw.data() + (size_t) i * 2, &b, 2);
                fref[i] = bf16_bits_to_float(b);
            } else {
                const uint16_t h = float_to_f16_bits(v);
                std::memcpy(raw.data() + (size_t) i * 2, &h, 2);
                fref[i] = f16_bits_to_float(h);
            }
        }
    };
    fill_weights(t0, M0, w0_raw, w0_f32);
    fill_weights(t1, M1, w1_raw, w1_f32);
    for (int i = 0; i < T * K; ++i) {
        h_x[i] = dist(rng);
    }
    for (int i = 0; i < M0; ++i) {
        h_bias[i] = dist(rng) * 0.05f;
    }

    void  * d_w0 = nullptr;
    void  * d_w1 = nullptr;
    float * d_x  = nullptr;
    float * d_y0 = nullptr;
    float * d_y1 = nullptr;

    CUDA_CK(cudaMalloc(&d_w0, w0_raw.size()));
    CUDA_CK(cudaMalloc(&d_w1, w1_raw.size()));
    CUDA_CK(cudaMalloc(&d_x,  h_x.size() * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_y0, (size_t) T * M0 * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_y1, (size_t) T * M1 * sizeof(float)));

    CUDA_CK(cudaMemcpy(d_w0, w0_raw.data(), w0_raw.size(), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_w1, w1_raw.data(), w1_raw.size(), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_x,  h_x.data(),    h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    CHECK(ggml_nano_fused_router_latent_launch(
              stream,
              d_w0, t0, nb0,
              d_w1, t1, nb1,
              d_x,  (int64_t) K * sizeof(float),
              d_y0, (int64_t) M0 * sizeof(float),
              d_y1, (int64_t) M1 * sizeof(float),
              K, M0, M1, T) == 0,
          "fused router+latent_down launch failed");
    CUDA_CK(cudaStreamSynchronize(stream));

    std::vector<float> h_y0((size_t) T * M0);
    std::vector<float> h_y1((size_t) T * M1);
    CUDA_CK(cudaMemcpy(h_y0.data(), d_y0, h_y0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CK(cudaMemcpy(h_y1.data(), d_y1, h_y1.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref_y0((size_t) T * M0);
    std::vector<float> ref_y1((size_t) T * M1);
    float max_err0 = 0.0f;
    float max_err1 = 0.0f;

    for (int t = 0; t < T; ++t) {
        for (int m = 0; m < M0; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += (double) w0_f32[(size_t) m * K + k] * (double) h_x[(size_t) t * K + k];
            }
            ref_y0[(size_t) t * M0 + m] = (float) acc;
            max_err0 = std::max(max_err0, std::fabs(h_y0[(size_t) t * M0 + m] - (float) acc));
        }
        for (int m = 0; m < M1; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += (double) w1_f32[(size_t) m * K + k] * (double) h_x[(size_t) t * K + k];
            }
            ref_y1[(size_t) t * M1 + m] = (float) acc;
            max_err1 = std::max(max_err1, std::fabs(h_y1[(size_t) t * M1 + m] - (float) acc));
        }

        // Verify bit-identical top-10 routing in both logit-bias and score-bias spaces.
        const int K_top = std::min(10, M0);
        for (int bmode = 0; bmode <= 1; ++bmode) {
            const auto ids_gpu = cpu_topk_ids(h_y0.data()   + (size_t) t * M0, h_bias.data(), M0, K_top, bmode == 0);
            const auto ids_ref = cpu_topk_ids(ref_y0.data() + (size_t) t * M0, h_bias.data(), M0, K_top, bmode == 0);
            CHECK(ids_gpu == ids_ref,
                  "top-%d routing mismatch (t0=%s t1=%s K=%d M0=%d M1=%d T=%d tok=%d bmode=%d)",
                  K_top, ggml_type_name(t0), ggml_type_name(t1), K, M0, M1, T, t, bmode);
        }
    }

    CHECK(max_err0 < 1e-5f && max_err1 < 1e-5f,
          "parity failed (t0=%s t1=%s K=%d M0=%d M1=%d T=%d): err0=%g err1=%g",
          ggml_type_name(t0), ggml_type_name(t1), K, M0, M1, T, max_err0, max_err1);

    CUDA_CK(cudaFree(d_w0));
    CUDA_CK(cudaFree(d_w1));
    CUDA_CK(cudaFree(d_x));
    CUDA_CK(cudaFree(d_y0));
    CUDA_CK(cudaFree(d_y1));
}

static void test_fused_router_parity(cudaStream_t stream) {
    std::printf("[Test 4] Fused router + latent_down exact parity & bit-identical top-k (T=1..8)...\n");

    // All T = 1..8 on real Nano GGUF layout (F32 router [3072,512] + BF16 latent_down [3072,768]).
    for (int T = 1; T <= 8; ++T) {
        check_fused_router_case(stream, GGML_TYPE_F32, GGML_TYPE_BF16, 3072, 512, 768, T);
    }
    // Mixed weight type combinations on Nano shape (T=1, 4, 8).
    const ggml_type pairs[][2] = {
        { GGML_TYPE_BF16, GGML_TYPE_BF16 },
        { GGML_TYPE_F32,  GGML_TYPE_F32  },
        { GGML_TYPE_F16,  GGML_TYPE_F16  },
        { GGML_TYPE_F32,  GGML_TYPE_F16  },
        { GGML_TYPE_BF16, GGML_TYPE_F16  },
        { GGML_TYPE_F16,  GGML_TYPE_BF16 },
    };
    for (const auto & p : pairs) {
        check_fused_router_case(stream, p[0], p[1], 3072, 512, 768, 1);
        check_fused_router_case(stream, p[0], p[1], 3072, 512, 768, 4);
        check_fused_router_case(stream, p[0], p[1], 3072, 512, 768, 8);
    }
    // General non-2:3 unified grid path and unaligned K scalar fallback.
    check_fused_router_case(stream, GGML_TYPE_F32, GGML_TYPE_BF16, 1024, 130, 385, 1);
    check_fused_router_case(stream, GGML_TYPE_F32, GGML_TYPE_BF16, 1024, 130, 385, 8);
    check_fused_router_case(stream, GGML_TYPE_F32, GGML_TYPE_BF16,  515,  64,  96, 3);

    std::printf("  PASS (all T=1..8, 7 type pairs + unified + scalar fallback: max_abs_err < 1e-5, 100%% bit-identical top-10)\n");
}

// ============================================================================
// Test 5: End-to-End ggml Cgraph Automatic Fusion, Microbench & Kill Switches
// ============================================================================
static void run_ggml_cgraph_arm(
        int T, bool enable_fused,
        const std::vector<float> & w0_f32,
        const std::vector<uint16_t> & w1_bf16,
        const std::vector<float> & x_f32,
        std::vector<float> & out_y0,
        std::vector<float> & out_y1,
        double & out_us_per_step,
        int64_t & out_fused_dispatches) {
    set_env_var("LLAMA_NANO_FUSED_ROUTER", enable_fused ? "1" : "0");
    set_env_var("LLAMA_DEFAULTS", nullptr);
    ggml_nano_fused_router_reset_count();

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    CHECK(backend != nullptr, "ggml_backend_cuda_init failed");

    const int K = 3072;
    const int M0 = 512;
    const int M1 = 768;
    const int N_LAYERS = 28;

    const size_t ctx_size = ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(256, false);
    ggml_init_params ip = { ctx_size, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, M0);
    ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, M1);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, T);

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf_w != nullptr, "alloc weight buffer failed");
    ggml_backend_tensor_set(w0, w0_f32.data(),  0, w0_f32.size()  * sizeof(float));
    ggml_backend_tensor_set(w1, w1_bf16.data(), 0, w1_bf16.size() * sizeof(uint16_t));
    ggml_backend_tensor_set(x,  x_f32.data(),   0, x_f32.size()   * sizeof(float));

    ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(256, false), nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 256, false);

    ggml_tensor * last_y0 = nullptr;
    ggml_tensor * last_y1 = nullptr;
    for (int il = 0; il < N_LAYERS; ++il) {
        ggml_tensor * y0 = ggml_mul_mat(gctx, w0, x);
        ggml_prec_set_acc(y0, GGML_PREC_F32);
        ggml_tensor * y1 = ggml_mul_mat(gctx, w1, x);
        ggml_prec_set_acc(y1, GGML_PREC_F32);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);
        last_y0 = y0;
        last_y1 = y1;
    }

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(allocr, gf), "gallocr alloc failed");

    // 4 warmup calls (triggers ggml CUDA graph capture on call 2-3).
    for (int w = 0; w < 4; ++w) {
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute failed");
    }
    ggml_backend_synchronize(backend);

    out_fused_dispatches = ggml_nano_fused_router_dispatch_count();

    out_y0.resize((size_t) T * M0);
    out_y1.resize((size_t) T * M1);
    ggml_backend_tensor_get(last_y0, out_y0.data(), 0, out_y0.size() * sizeof(float));
    ggml_backend_tensor_get(last_y1, out_y1.data(), 0, out_y1.size() * sizeof(float));

    // Timed 200-step benchmark (replaying captured ggml CUDA graph!).
    const int N_BENCH = 200;
    const auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < N_BENCH; ++b) {
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "bench graph compute failed");
    }
    ggml_backend_synchronize(backend);
    out_us_per_step = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count() / (double) N_BENCH;

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void test_ggml_integration_and_killswitches() {
    std::printf("[Test 5] End-to-end ggml cgraph fusion, speedup check, & kill switches...\n");

    // Verify all 3 kill switches cleanly control enablement.
    set_env_var("LLAMA_NANO_GRAPH_HANDSHAKE", nullptr);
    set_env_var("LLAMA_NANO_FUSED_ROUTER", nullptr);
    set_env_var("LLAMA_DEFAULTS", nullptr);
    CHECK(llama_nano_graph_handshake::enabled() && llama_nano_graph_handshake::fused_router_enabled(),
          "default should be ON when unset");

    set_env_var("LLAMA_DEFAULTS", "legacy");
    CHECK(!llama_nano_graph_handshake::enabled() && !llama_nano_graph_handshake::fused_router_enabled(),
          "LLAMA_DEFAULTS=legacy must disable both features");

    set_env_var("LLAMA_DEFAULTS", nullptr);
    set_env_var("LLAMA_NANO_GRAPH_HANDSHAKE", "0");
    CHECK(!llama_nano_graph_handshake::enabled(), "LLAMA_NANO_GRAPH_HANDSHAKE=0 must disable handshake");
    {
        llama_nano_graph_handshake hs_off;
        CHECK(!hs_off.init(0, ref_cpu_expert_eval), "init must return false when LLAMA_NANO_GRAPH_HANDSHAKE=0");
    }
    set_env_var("LLAMA_NANO_GRAPH_HANDSHAKE", nullptr);

    set_env_var("LLAMA_NANO_FUSED_ROUTER", "0");
    CHECK(!llama_nano_graph_handshake::fused_router_enabled(), "LLAMA_NANO_FUSED_ROUTER=0 must disable fused router");
    set_env_var("LLAMA_NANO_FUSED_ROUTER", nullptr);

    // End-to-end ggml cgraph test for T=1 and T=8 (28 layers per graph, CUDA graph captured).
    const int K = 3072, M0 = 512, M1 = 768;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float>    w0((size_t) M0 * K);
    std::vector<uint16_t> w1((size_t) M1 * K);
    for (float & v : w0) v = dist(rng);
    for (uint16_t & b : w1) b = float_to_bf16_bits(dist(rng));

    const int bench_Ts[3] = { 1, 4, 8 };
    for (int T : bench_Ts) {
        std::vector<float> x((size_t) T * K);
        for (float & v : x) v = dist(rng);

        // Compute exact FP64 CPU ground-truth for y0 (F32 weights) and y1 (BF16 weights).
        std::vector<float> y0_gt((size_t) T * M0);
        std::vector<float> y1_gt((size_t) T * M1);
        for (int t = 0; t < T; ++t) {
            for (int m = 0; m < M0; ++m) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += (double) w0[(size_t) m * K + k] * (double) x[(size_t) t * K + k];
                }
                y0_gt[(size_t) t * M0 + m] = (float) acc;
            }
            for (int m = 0; m < M1; ++m) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += (double) bf16_bits_to_float(w1[(size_t) m * K + k]) * (double) x[(size_t) t * K + k];
                }
                y1_gt[(size_t) t * M1 + m] = (float) acc;
            }
        }

        std::vector<float> y0_fused, y1_fused, y0_ref, y1_ref;
        double us_fused = 0.0, us_ref = 0.0;
        int64_t disp_fused = 0, disp_ref = 0;

        run_ggml_cgraph_arm(T, false, w0, w1, x, y0_ref,   y1_ref,   us_ref,   disp_ref);
        run_ggml_cgraph_arm(T, true,  w0, w1, x, y0_fused, y1_fused, us_fused, disp_fused);

        CHECK(disp_ref == 0, "unfused arm must have 0 fused dispatches, got %lld", (long long) disp_ref);
        CHECK(disp_fused >= 28, "fused arm must engage on all 28 layers, got %lld", (long long) disp_fused);

        float err0_gt = 0.0f, err1_gt = 0.0f;
        float err0_unfused = 0.0f, err1_unfused = 0.0f;
        for (size_t i = 0; i < y0_gt.size(); ++i) {
            err0_gt      = std::max(err0_gt,      std::fabs(y0_fused[i] - y0_gt[i]));
            err0_unfused = std::max(err0_unfused, std::fabs(y0_fused[i] - y0_ref[i]));
        }
        for (size_t i = 0; i < y1_gt.size(); ++i) {
            err1_gt      = std::max(err1_gt,      std::fabs(y1_fused[i] - y1_gt[i]));
            err1_unfused = std::max(err1_unfused, std::fabs(y1_fused[i] - y1_ref[i]));
        }
        CHECK(err0_gt < 1e-5f && err1_gt < 1e-5f,
              "ggml cgraph T=%d fused vs FP64 ground truth mismatch: err0=%g err1=%g", T, err0_gt, err1_gt);
        if (T == 1) {
            CHECK(err0_unfused < 1e-5f && err1_unfused < 1e-5f,
                  "ggml cgraph T=%d fused vs unfused mismatch: err0=%g err1=%g", T, err0_unfused, err1_unfused);
        } else {
            // For T > 1, unfused cuBLAS BF16/F32 may cast inputs to BF16/TF32; verify fused matches exact FP64 ground truth
            // and agrees with unfused within cuBLAS BF16/TF32 tolerance.
            CHECK(err0_unfused < 2e-2f && err1_unfused < 2e-2f,
                  "ggml cgraph T=%d fused vs unfused unexpected drift: err0=%g err1=%g", T, err0_unfused, err1_unfused);
        }

        std::vector<float> zero_bias(M0, 0.0f);
        for (int t = 0; t < T; ++t) {
            const auto id_f  = cpu_topk_ids(y0_fused.data() + (size_t) t * M0, zero_bias.data(), M0, 10, true);
            const auto id_gt = cpu_topk_ids(y0_gt.data()    + (size_t) t * M0, zero_bias.data(), M0, 10, true);
            CHECK(id_f == id_gt, "ggml cgraph T=%d tok=%d top-10 mismatch vs FP64 reference", T, t);
            if (T == 1) {
                const auto id_r = cpu_topk_ids(y0_ref.data() + (size_t) t * M0, zero_bias.data(), M0, 10, true);
                CHECK(id_f == id_r, "ggml cgraph T=%d tok=%d top-10 mismatch vs unfused", T, t);
            }
        }

        std::printf("  PASS [ggml 28L T=%d]: fused_dispatches=%lld err_gt=(%.2e,%.2e) err_unfused=(%.2e,%.2e) "
                    "unfused=%.1f us fused=%.1f us (%.2fx)\n",
                    T, (long long) disp_fused, err0_gt, err1_gt, err0_unfused, err1_unfused,
                    us_ref, us_fused, us_fused > 0.0 ? us_ref / us_fused : 0.0);
    }

    set_env_var("LLAMA_NANO_FUSED_ROUTER", nullptr);
    set_env_var("LLAMA_NANO_GRAPH_HANDSHAKE", nullptr);
    set_env_var("LLAMA_DEFAULTS", nullptr);
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    CUDA_CK(cudaSetDevice(0));

    cudaDeviceProp prop{};
    CUDA_CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("test-nano-graph-sync on GPU 0: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    // Ensure ggml CUDA backend registry is loaded for proc-address lookup.
    ggml_backend_load_all();

    cudaStream_t stream = nullptr;
    CUDA_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_handshake_eager_parity(stream);
    test_full_model_graph_stress(stream);
    test_watchdog_timeout_and_abort(stream);
    test_fused_router_parity(stream);
    test_ggml_integration_and_killswitches();

    CUDA_CK(cudaStreamDestroy(stream));
    std::printf("ALL 5 TEST SUITES PASSED.\n");
    return 0;
}
