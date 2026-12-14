// 0-ULP parity test for GGML_CUDA_AI4_FAST_BALANCED (0 = baseline, 1 = width-specialized + balanced, 2 = general balanced).
// Runs AIT2_U, AIT3_U, and AIT4_U dense decode across balanced, specialized, and uneven K widths at N = 1, 4, 8
// and verifies bit-exact equality against the baseline path.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-ai4.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
static int set_env_var(const char * k, const char * v) { return _putenv_s(k, v); }
static int get_pid() { return _getpid(); }
static int spawn_self_run(const char * exe, const char * out_path) {
    const std::string qexe = std::string("\"") + exe + "\"";
    const std::string qout = std::string("\"") + out_path + "\"";
    const char * const argv_child[] = { qexe.c_str(), "--run", qout.c_str(), nullptr };
    return (int) _spawnv(_P_WAIT, exe, argv_child);
}
#else
#include <sys/wait.h>
#include <unistd.h>
static int set_env_var(const char * k, const char * v) { return setenv(k, v, 1); }
static int get_pid() { return (int) getpid(); }
static int spawn_self_run(const char * exe, const char * out_path) {
    const pid_t child = fork();
    if (child < 0) {
        return -1;
    }
    if (child == 0) {
        char * const argv_child[] = {
            const_cast<char *>(exe),
            const_cast<char *>("--run"),
            const_cast<char *>(out_path),
            nullptr
        };
        execv(exe, argv_child);
        _exit(127);
    }
    int status = 0;
    if (waitpid(child, &status, 0) < 0) {
        return -1;
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    return 1;
}
#endif

static uint32_t xorshift32(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void fill_ai_unit_weights(std::vector<uint8_t> & buf, int rate, int64_t M, int64_t K, uint32_t seed) {
    const size_t slab_b = (size_t) ai4x_slab_bytes_k(K, rate);
    const size_t ub     = (size_t) AI4U_UNIT_BYTES(rate);
    const int64_t n_slabs = M / AI4_TR;
    const int64_t n_units = K / AI4U_UK;
    buf.resize((size_t) n_slabs * slab_b);

    uint32_t rng = seed;
    for (int64_t s = 0; s < n_slabs; ++s) {
        uint8_t * slab = buf.data() + (size_t) s * slab_b;
        for (int64_t u = 0; u < n_units; ++u) {
            uint8_t * unit = slab + (size_t) u * ub;
            // 16 positive finite FP16 scales in ~[0.0156, 0.0625]
            uint16_t sc[AI4_TR];
            for (int r = 0; r < AI4_TR; ++r) {
                sc[r] = (uint16_t) (0x2400u + (xorshift32(rng) & 0x07FFu));
            }
            std::memcpy(unit, sc, sizeof(sc));
            for (size_t i = AI4U_SCALE_BYTES; i < ub; ++i) {
                unit[i] = (uint8_t) (xorshift32(rng) & 0xFFu);
            }
        }
    }
}

static void fill_activations(std::vector<float> & x, int64_t K, int64_t N, uint32_t seed) {
    x.resize((size_t) K * (size_t) N);
    uint32_t rng = seed;
    for (size_t i = 0; i < x.size(); ++i) {
        const int32_t v = (int32_t) (xorshift32(rng) & 0xFFFFu) - 32768;
        x[i] = (float) v * (1.0f / 32768.0f);
    }
}

// M = 256 ensures every (rate, K, N) case takes the fast Ampere decode kernel instead of small-M fallbacks.
static constexpr int64_t kTestM = 256;
static constexpr int64_t kTestKs[] = { 2560, 3072, 3584, 4096, 4352, 5120, 5376, 6144, 7680, 8192, 10240, 17408 };
static constexpr int64_t kTestNs[] = { 1, 4, 8 };

static size_t expected_output_floats() {
    size_t n_sum = 0;
    for (int64_t N : kTestNs) {
        n_sum += (size_t) N;
    }
    // 3 rates * 12 K widths * (1+4+8) * M + 2 mixed-layout siblings (AIT3_U + AIT4_U sharing x at K=5120, N=4)
    return (3u * (sizeof(kTestKs) / sizeof(kTestKs[0])) * n_sum + 2u * 4u) * (size_t) kTestM;
}

static bool cuda0_is_ampere_or_newer() {
    if (ggml_backend_cuda_get_device_count() <= 0) {
        return false;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess) {
        return false;
    }
    return major >= 8;
}

static int run_all_cases(const char * out_path) {
    if (!cuda0_is_ampere_or_newer()) {
        return 77;
    }

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (backend == nullptr) {
        std::fprintf(stderr, "test-ai4-decode-fast-balanced: failed to init CUDA0\n");
        return 1;
    }

    FILE * fp = std::fopen(out_path, "wb");
    if (fp == nullptr) {
        std::fprintf(stderr, "test-ai4-decode-fast-balanced: cannot open %s for writing\n", out_path);
        ggml_backend_free(backend);
        return 1;
    }

    const ggml_type types[] = { GGML_TYPE_AIT2_U, GGML_TYPE_AIT3_U, GGML_TYPE_AIT4_U };
    const int rates[]       = { 2, 3, 4 };

    int rc = 0;
    for (int ti = 0; ti < 3 && rc == 0; ++ti) {
        for (int64_t K : kTestKs) {
            std::vector<uint8_t> w_host;
            fill_ai_unit_weights(w_host, rates[ti], kTestM, K, (uint32_t) (0xA1400000u + ti * 100000u + (uint32_t) K));

            for (int64_t N : kTestNs) {
                std::vector<float> x_host;
                fill_activations(x_host, K, N, (uint32_t) (0xB2500000u + ti * 100000u + (uint32_t) K * 13u + (uint32_t) N));

                const size_t ctx_size = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
                std::vector<uint8_t> ctx_mem(ctx_size);
                ggml_init_params params = { ctx_size, ctx_mem.data(), true };
                ggml_context * ctx = ggml_init(params);

                ggml_tensor * w = ggml_new_tensor_2d(ctx, types[ti], K, kTestM);
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
                ggml_tensor * y = ggml_mul_mat(ctx, w, x);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                if (buf == nullptr) {
                    std::fprintf(stderr, "alloc failed for type=%d K=%lld N=%lld\n", (int) types[ti], (long long) K, (long long) N);
                    ggml_free(ctx);
                    rc = 1;
                    break;
                }

                ggml_backend_tensor_set(w, w_host.data(), 0, w_host.size());
                ggml_backend_tensor_set(x, x_host.data(), 0, x_host.size() * sizeof(float));

                const ggml_status st = ggml_backend_graph_compute(backend, gf);
                if (st != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "compute failed for type=%d K=%lld N=%lld\n", (int) types[ti], (long long) K, (long long) N);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    rc = 1;
                    break;
                }

                std::vector<float> y_host((size_t) kTestM * (size_t) N);
                ggml_backend_tensor_get(y, y_host.data(), 0, y_host.size() * sizeof(float));

                double energy = 0.0;
                for (float v : y_host) {
                    if (!std::isfinite(v)) {
                        std::fprintf(stderr, "non-finite output for type=%d K=%lld N=%lld\n", (int) types[ti], (long long) K, (long long) N);
                        rc = 1;
                        break;
                    }
                    energy += (double) v * (double) v;
                }
                if (rc == 0 && energy <= 0.0) {
                    std::fprintf(stderr, "zero output energy for type=%d K=%lld N=%lld\n", (int) types[ti], (long long) K, (long long) N);
                    rc = 1;
                }
                if (rc == 0) {
                    if (std::fwrite(y_host.data(), sizeof(float), y_host.size(), fp) != y_host.size()) {
                        rc = 1;
                    }
                }

                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                if (rc != 0) {
                    break;
                }
            }
            if (rc != 0) {
                break;
            }
        }
    }

    // Mixed-layout sibling check: one shared activation x consumed by AIT3_U (PLAIN) and AIT4_U (M30) in the same graph.
    if (rc == 0) {
        const int64_t K = 5120;
        const int64_t N = 4;
        std::vector<uint8_t> w3_host, w4_host;
        std::vector<float>   x_host;
        fill_ai_unit_weights(w3_host, 3, kTestM, K, 0xD3005120u);
        fill_ai_unit_weights(w4_host, 4, kTestM, K, 0xD4005120u);
        fill_activations(x_host, K, N, 0xE5005120u);

        const size_t ctx_size = ggml_tensor_overhead() * 12 + ggml_graph_overhead();
        std::vector<uint8_t> ctx_mem(ctx_size);
        ggml_init_params params = { ctx_size, ctx_mem.data(), true };
        ggml_context * ctx = ggml_init(params);

        ggml_tensor * w3 = ggml_new_tensor_2d(ctx, GGML_TYPE_AIT3_U, K, kTestM);
        ggml_tensor * w4 = ggml_new_tensor_2d(ctx, GGML_TYPE_AIT4_U, K, kTestM);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * y3 = ggml_mul_mat(ctx, w3, x);
        ggml_tensor * y4 = ggml_mul_mat(ctx, w4, x);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y3);
        ggml_build_forward_expand(gf, y4);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (buf == nullptr) {
            rc = 1;
        } else {
            ggml_backend_tensor_set(w3, w3_host.data(), 0, w3_host.size());
            ggml_backend_tensor_set(w4, w4_host.data(), 0, w4_host.size());
            ggml_backend_tensor_set(x,  x_host.data(),  0, x_host.size() * sizeof(float));
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                rc = 1;
            } else {
                std::vector<float> o3((size_t) kTestM * (size_t) N), o4((size_t) kTestM * (size_t) N);
                ggml_backend_tensor_get(y3, o3.data(), 0, o3.size() * sizeof(float));
                ggml_backend_tensor_get(y4, o4.data(), 0, o4.size() * sizeof(float));
                if (std::fwrite(o3.data(), sizeof(float), o3.size(), fp) != o3.size() ||
                        std::fwrite(o4.data(), sizeof(float), o4.size(), fp) != o4.size()) {
                    rc = 1;
                }
            }
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
    }

    if (std::fclose(fp) != 0) {
        std::fprintf(stderr, "test-ai4-decode-fast-balanced: fclose failed on %s\n", out_path);
        rc = 1;
    }
    ggml_backend_free(backend);
    return rc;
}

static bool read_file_bytes(const std::string & path, std::vector<uint8_t> & out) {
    FILE * fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        return false;
    }
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return false;
    }
    const long sz = std::ftell(fp);
    if (sz <= 0 || std::fseek(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return false;
    }
    out.resize((size_t) sz);
    const bool ok = std::fread(out.data(), 1, (size_t) sz, fp) == (size_t) sz;
    if (std::fclose(fp) != 0) {
        return false;
    }
    return ok;
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--run") == 0) {
        return run_all_cases(argv[2]);
    }

    if (!cuda0_is_ampere_or_newer()) {
        std::printf("test-ai4-decode-fast-balanced: SKIP (no Ampere+ CUDA device)\n");
        return 77;
    }

    const int pid = get_pid();
    const std::string base = "test_ai4_fast_bal_" + std::to_string(pid);
    const std::string p0 = base + "_m0.bin";
    const std::string p1 = base + "_m1.bin";
    const std::string p2 = base + "_m2.bin";
    const std::string p3 = base + "_m30.bin";

    auto cleanup = [&]() {
        std::remove(p0.c_str());
        std::remove(p1.c_str());
        std::remove(p2.c_str());
        std::remove(p3.c_str());
    };

    auto run_child = [&](const char * mode_str, const char * m30_str, const std::string & out_path) -> int {
        set_env_var("GGML_CUDA_AI4_REF", "0");
        set_env_var("GGML_CUDA_AI23_SMALL_SPLIT", "0");
        set_env_var("GGML_CUDA_AI4_DECODE_FAST", "1");
        set_env_var("GGML_CUDA_AI4_FAST_BALANCED", mode_str);
        set_env_var("GGML_CUDA_AI4_FAST_M30", m30_str);
        return spawn_self_run(argv[0], out_path.c_str());
    };

    const int r0 = run_child("0", "0", p0);
    if (r0 == 77) { cleanup(); return 77; }
    const int r1 = run_child("1", "0", p1);
    const int r2 = run_child("2", "0", p2);
    const int r3 = run_child("0", "1", p3);
    if (r0 != 0 || r1 != 0 || r2 != 0 || r3 != 0) {
        std::fprintf(stderr, "test-ai4-decode-fast-balanced: child failed (r0=%d r1=%d r2=%d r3=%d)\n", r0, r1, r2, r3);
        cleanup();
        return 1;
    }

    std::vector<uint8_t> b0, b1, b2, b3;
    if (!read_file_bytes(p0, b0) || !read_file_bytes(p1, b1) || !read_file_bytes(p2, b2) || !read_file_bytes(p3, b3)) {
        std::fprintf(stderr, "test-ai4-decode-fast-balanced: failed reading output files\n");
        cleanup();
        return 1;
    }
    cleanup();

    const size_t want_floats = expected_output_floats();
    const size_t want_bytes  = want_floats * sizeof(float);
    if (b0.size() != want_bytes || b1.size() != want_bytes || b2.size() != want_bytes || b3.size() != want_bytes) {
        std::fprintf(stderr, "test-ai4-decode-fast-balanced: size mismatch (%zu / %zu / %zu / %zu vs expected %zu)\n",
                     b0.size(), b1.size(), b2.size(), b3.size(), want_bytes);
        return 1;
    }

    const int d1 = std::memcmp(b0.data(), b1.data(), want_bytes);
    const int d2 = std::memcmp(b0.data(), b2.data(), want_bytes);
    const int d3 = std::memcmp(b0.data(), b3.data(), want_bytes);
    if (d1 != 0 || d2 != 0 || d3 != 0) {
        std::fprintf(stderr, "test-ai4-decode-fast-balanced: BIT MISMATCH (mode1=%d mode2=%d m30=%d across %zu floats)\n",
                     d1, d2, d3, want_floats);
        return 1;
    }

    std::printf("test-ai4-decode-fast-balanced: PASS (0-ULP bit-identical across 108 cases, %zu floats, modes 0/1/2 + M30)\n",
                want_floats);
    return 0;
}
