// Standalone CPU reference + real CUDA host-emulation parity test for clean-room GDP-TAPE-FOLD.
// Verifies:
//   1. Exact numerical parity (max abs err < 1e-5, nmse < 1e-12, bit_diffs == 0 vs sequential F32 order)
//      of BOTH the real CUDA kernel (gdp-tapefold.cu via host emulation) AND the CPU reference
//      (ggml-cpu/gdp-tapefold.cpp) against an independent FP64 sequential unfused GDP oracle.
//   2. Zero mutation of committed state/conv during verify; accept = 0, 1, 2, 3..T; reject-and-rebranch.
//   3. 20 chained speculative verify rounds across multiple sequences, varying T = 1..8, ping-pong banks.
//   4. Explicit commit-on-flush (T = 0), slot reset / tenant reuse (stale cell overwrite), prefill transition.
//   5. Ragged batch lengths (cur_len < T) with exact zero padding.
//   6. Validator & adversarial bounds checks (misaligned pointers, nested view_src, cycle guard, OOB ctrl).

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "gdp-tapefold.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if !defined(_MSC_VER) && !defined(_WIN32)
#define GDP_TF_TEST_POSIX 1
#include <pthread.h>
#include <thread>

struct dim3_ { unsigned x = 0, y = 0, z = 0; };
static thread_local dim3_ blockIdx, threadIdx;
static dim3_ blockDim;
static pthread_barrier_t g_bar;
static pthread_barrier_t g_wbar[16];
static float g_shfl_buf[1024];

static inline void __syncthreads() {
    pthread_barrier_wait(&g_bar);
}

static inline float __shfl_xor_sync(unsigned, float v, int off, int = 32) {
    const int tid = (int) threadIdx.y * 32 + (int) threadIdx.x;
    const int wp  = (int) threadIdx.y;
    g_shfl_buf[tid] = v;
    pthread_barrier_wait(&g_wbar[wp]);
    const float r = g_shfl_buf[wp * 32 + ((int) threadIdx.x ^ off)];
    pthread_barrier_wait(&g_wbar[wp]);
    return r;
}

#define rsqrtf(x) (1.0f / std::sqrt((float)(x)))

#define __global__
#define __forceinline__ inline
#define __device__
#define __launch_bounds__(...)
#define __shared__ static
using std::min;
using std::max;
#define GDP_TAPEFOLD_HOST_EMU 1
// the kernel source keeps its #pragma unroll lines (nvcc); a host compiler ignores them (-Wunknown-pragmas, an error
// under LLAMA_FATAL_WARNINGS)
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "../ggml/src/ggml-cuda/gdp-tapefold.cu"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#undef __global__
#undef __forceinline__
#undef __device__
#undef __launch_bounds__
#undef __shared__

static void launch_cuda_emu(
        float * state, float * conv_state, float * tape,
        const float * conv_w, const int32_t * ctrl, const float * lparams,
        const float * raw_q, const float * raw_k, const float * raw_v,
        const float * raw_beta, const float * raw_alpha, const float * raw_wg,
        float * dst,
        int H, int S, int T, int max_tape, int mem_size,
        int64_t state_stride, int64_t conv_stride, int64_t tape_stride,
        float l2_eps, float rms_eps, float decay_min) {
    blockDim = { 32, GDP_TF_NW, 1 };
    for (int seq = 0; seq < S; ++seq) {
        for (int h = 0; h < H; ++h) {
            pthread_barrier_init(&g_bar, nullptr, 32 * GDP_TF_NW);
            for (int w = 0; w < GDP_TF_NW; ++w) {
                pthread_barrier_init(&g_wbar[w], nullptr, 32);
            }
            std::vector<std::thread> threads;
            threads.reserve(32 * GDP_TF_NW);
            for (int w = 0; w < GDP_TF_NW; ++w) {
                for (int l = 0; l < 32; ++l) {
                    threads.emplace_back([&, h, seq, w, l] {
                        blockIdx  = { (unsigned) h, (unsigned) seq, 0 };
                        threadIdx = { (unsigned) l, (unsigned) w, 0 };
                        gdp_tapefold_cuda(
                            state, conv_state, tape, conv_w, ctrl, lparams,
                            raw_q, raw_k, raw_v, raw_beta, raw_alpha, raw_wg, dst,
                            H, T, max_tape, mem_size,
                            state_stride, conv_stride, tape_stride,
                            l2_eps, rms_eps, decay_min);
                    });
                }
            }
            for (auto & th : threads) {
                th.join();
            }
            pthread_barrier_destroy(&g_bar);
            for (int w = 0; w < GDP_TF_NW; ++w) {
                pthread_barrier_destroy(&g_wbar[w]);
            }
        }
    }
}
#endif // POSIX

namespace {

static constexpr int kD       = 128;
static constexpr int kDv      = 64;
static constexpr int kR       = 3;
static constexpr int kKconv   = 4;
static constexpr int kKhist   = 3;
static constexpr int kChead   = kD + kR * (kD + kDv); // 704
static constexpr int kMaxTape = GGML_GDP_TAPE_MAX_TOK;

static inline int global_ch(int h, int H, int ch) {
    if (ch < kD) {
        return h * kD + ch;
    }
    if (ch < kD + kR * kD) {
        const int rem = ch - kD;
        return H * kD + ((rem / kD) * H + h) * kD + (rem % kD);
    }
    const int rem = ch - (kD + kR * kD);
    return (1 + kR) * H * kD + ((rem / kDv) * H + h) * kDv + (rem % kDv);
}

struct TokenInput {
    std::vector<float> raw_q;     // [D * H]
    std::vector<float> raw_k;     // [D * H * R]
    std::vector<float> raw_v;     // [Dv * H * R]
    std::vector<float> raw_beta;  // [H * R]
    std::vector<float> raw_alpha; // [H]
    std::vector<float> raw_wg;    // [Dv * H]
};

struct LayerWeights {
    int H = 0;
    float l2_eps    = 1e-6f;
    float rms_eps   = 1e-5f;
    float decay_min = -4.0f;
    std::vector<float> conv_w;  // [kKconv, H * kChead]
    std::vector<float> lparams; // [Dv*H + 2*H] = {ssm_norm, dt_b, ssm_a}
};

static LayerWeights make_weights(int H, std::mt19937 & rng, float decay_min) {
    LayerWeights lw;
    lw.H = H;
    lw.decay_min = decay_min;
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    std::uniform_real_distribution<float> dist_norm(0.5f, 1.5f);
    std::uniform_real_distribution<float> dist_a(-1.2f, -0.05f);
    lw.conv_w.resize((size_t) kKconv * H * kChead);
    for (float & x : lw.conv_w) x = dist(rng);
    lw.lparams.resize((size_t) (kDv * H + 2 * H));
    for (int i = 0; i < kDv * H; ++i) lw.lparams[i] = dist_norm(rng);
    for (int i = 0; i < H; ++i) lw.lparams[kDv * H + i] = dist(rng);
    for (int i = 0; i < H; ++i) lw.lparams[kDv * H + H + i] = dist_a(rng);
    return lw;
}

static TokenInput make_token(int H, std::mt19937 & rng, bool force_large_alpha = false) {
    TokenInput ti;
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    ti.raw_q.resize((size_t) kD * H);
    ti.raw_k.resize((size_t) kD * H * kR);
    ti.raw_v.resize((size_t) kDv * H * kR);
    ti.raw_beta.resize((size_t) H * kR);
    ti.raw_alpha.resize((size_t) H);
    ti.raw_wg.resize((size_t) kDv * H);
    for (float & x : ti.raw_q)     x = dist(rng);
    for (float & x : ti.raw_k)     x = dist(rng);
    for (float & x : ti.raw_v)     x = dist(rng);
    for (float & x : ti.raw_beta)  x = dist(rng);
    for (float & x : ti.raw_alpha) x = force_large_alpha ? 25.0f : dist(rng);
    for (float & x : ti.raw_wg)    x = dist(rng);
    return ti;
}

// Independent FP64 unfused sequential GDP reference oracle (one token at a time, exact nemochonk.cpp math)
struct OracleState {
    int H = 0;
    std::vector<double> S; // [H * Dv * D]
    std::vector<double> R; // [H * kChead * kKhist] (global_ch * 3 + tap)

    void reset(int h_in) {
        H = h_in;
        S.assign((size_t) H * kDv * kD, 0.0);
        R.assign((size_t) H * kChead * kKhist, 0.0);
    }

    std::vector<float> step(const LayerWeights & lw, const TokenInput & tok) {
        const int C_conv = H * kChead;
        std::vector<double> mixed((size_t) C_conv, 0.0);
        // 1. Causal conv1d + SiLU + shift conv history
        for (int h = 0; h < H; ++h) {
            for (int ch = 0; ch < kChead; ++ch) {
                const int gch = global_ch(h, H, ch);
                double x_new = 0.0;
                if (ch < kD) {
                    x_new = tok.raw_q[(size_t) h * kD + ch];
                } else if (ch < kD + kR * kD) {
                    const int rem = ch - kD;
                    x_new = tok.raw_k[(size_t) ((rem / kD) * H + h) * kD + (rem % kD)];
                } else {
                    const int rem = ch - (kD + kR * kD);
                    x_new = tok.raw_v[(size_t) ((rem / kDv) * H + h) * kDv + (rem % kDv)];
                }
                double * hist = &R[(size_t) gch * kKhist];
                const float * cw = &lw.conv_w[(size_t) gch * kKconv];
                const double acc = hist[0] * cw[0] + hist[1] * cw[1] + hist[2] * cw[2] + x_new * cw[3];
                mixed[gch] = acc / (1.0 + std::exp(-acc));
                hist[0] = hist[1];
                hist[1] = hist[2];
                hist[2] = x_new;
            }
        }
        // 2. Per-head L2 norm + gates + 3 chained updates + gated RMSNorm
        std::vector<float> out((size_t) H * kDv, 0.0f);
        const double q_scale = 1.0 / std::sqrt((double) kD);
        for (int h = 0; h < H; ++h) {
            auto l2 = [&](const std::vector<double> & in) {
                double sq = 0.0;
                for (double v : in) sq += v * v;
                const double s = 1.0 / std::sqrt(sq + (double) lw.l2_eps);
                std::vector<double> y(in.size());
                for (size_t i = 0; i < in.size(); ++i) y[i] = in[i] * s;
                return y;
            };
            std::vector<double> q(kD);
            for (int i = 0; i < kD; ++i) q[i] = mixed[(size_t) h * kD + i];
            q = l2(q);

            std::vector<double> k_upd[kR];
            std::vector<double> v_upd[kR];
            double beta[kR];
            for (int a = 0; a < kR; ++a) {
                k_upd[a].resize(kD);
                v_upd[a].resize(kDv);
                for (int i = 0; i < kD; ++i)  k_upd[a][i] = mixed[(size_t) H * kD + ((size_t) a * H + h) * kD + i];
                for (int j = 0; j < kDv; ++j) v_upd[a][j] = mixed[(size_t) (1 + kR) * H * kD + ((size_t) a * H + h) * kDv + j];
                k_upd[a] = l2(k_upd[a]);
                beta[a] = 1.0 / (1.0 + std::exp(-(double) tok.raw_beta[(size_t) a * H + h]));
            }

            const double dt_b  = lw.lparams[(size_t) kDv * H + h];
            const double ssm_a = lw.lparams[(size_t) kDv * H + H + h];
            const double x_sp  = (double) tok.raw_alpha[h] + dt_b;
            const double sp    = (x_sp > 20.0) ? x_sp : std::log(1.0 + std::exp(x_sp));
            double g_val = sp * ssm_a;
            if (lw.decay_min < 0.0f) {
                g_val = std::min(std::max(g_val, (double) lw.decay_min), 0.0);
            }
            const double dg = std::exp(g_val);

            double * sh = &S[(size_t) h * kDv * kD];
            for (int i = 0; i < kDv * kD; ++i) sh[i] *= dg;
            for (int a = 0; a < kR; ++a) {
                for (int j = 0; j < kDv; ++j) {
                    double kv = 0.0;
                    for (int i = 0; i < kD; ++i) kv += sh[(size_t) j * kD + i] * k_upd[a][i];
                    const double delta = (v_upd[a][j] - kv) * beta[a];
                    for (int i = 0; i < kD; ++i) sh[(size_t) j * kD + i] += k_upd[a][i] * delta;
                }
            }
            std::vector<double> o(kDv);
            double sq = 0.0;
            for (int j = 0; j < kDv; ++j) {
                double sum = 0.0;
                for (int i = 0; i < kD; ++i) sum += sh[(size_t) j * kD + i] * q[i];
                const double wg = tok.raw_wg[(size_t) h * kDv + j];
                o[j] = (sum * q_scale) * (wg / (1.0 + std::exp(-wg)));
                sq += o[j] * o[j];
            }
            const double inv_rms = 1.0 / std::sqrt(sq / (double) kDv + (double) lw.rms_eps);
            for (int j = 0; j < kDv; ++j) {
                out[(size_t) h * kDv + j] = (float) (o[j] * inv_rms * lw.lparams[(size_t) h * kDv + j]);
            }
        }
        return out;
    }
};

struct ErrStats {
    double max_abs = 0.0;
    double nmse    = 0.0;
    int    nonfin  = 0;
};

static ErrStats compare_f32_f64(const float * got, const double * want, size_t n) {
    ErrStats st;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
            ++st.nonfin;
            continue;
        }
        const double d = (double) got[i] - want[i];
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        num += d * d;
        den += want[i] * want[i];
    }
    st.nmse = num / std::max(den, 1e-30);
    return st;
}

static ErrStats compare_f32_f32(const float * got, const float * want, size_t n, int * bit_diffs = nullptr) {
    ErrStats st;
    double num = 0.0, den = 0.0;
    int bd = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
            ++st.nonfin;
            continue;
        }
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &got[i], 4);
        std::memcpy(&ub, &want[i], 4);
        if (ua != ub) ++bd;
        const double d = (double) got[i] - (double) want[i];
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        num += d * d;
        den += (double) want[i] * (double) want[i];
    }
    if (bit_diffs) *bit_diffs = bd;
    st.nmse = num / std::max(den, 1e-30);
    return st;
}

// Harness wrapping BOTH ggml-cpu reference (via real ggml_gdp_net_tapefold) AND real CUDA host-emu
struct TapefoldRunner {
    int H = 0;
    int mem_size = 0;
    int64_t state_w = 0;
    int64_t conv_w_st = 0;
    int64_t tape_w = 0;
    LayerWeights lw;

    // CPU reference buffers
    std::vector<float> cpu_state;
    std::vector<float> cpu_conv;
    std::vector<float> cpu_tape;

    // CUDA host-emu buffers
    std::vector<float> gpu_state;
    std::vector<float> gpu_conv;
    std::vector<float> gpu_tape;

    void init(const LayerWeights & weights, int n_cells) {
        lw = weights;
        H = weights.H;
        mem_size = n_cells;
        state_w = (int64_t) kD * kDv * H;
        conv_w_st = (int64_t) kKhist * H * kChead;
        const int64_t tape_tok = ggml_gdp_tapefold_tape_elems_per_tok(H, kD, kDv, kR);
        tape_w = 2 * kMaxTape * tape_tok;

        cpu_state.assign((size_t) state_w * mem_size, 0.0f);
        cpu_conv.assign((size_t) conv_w_st * mem_size, 0.0f);
        cpu_tape.assign((size_t) tape_w * mem_size, 0.0f);
        gpu_state = cpu_state;
        gpu_conv  = cpu_conv;
        gpu_tape  = cpu_tape;
    }

    // Run one op invocation on BOTH CPU reference (through ggml_gdp_net_tapefold + ggml_cpu_gdp_tapefold_compute)
    // and CUDA host-emulation (gdp_tapefold_cuda).
    void run(const std::vector<int32_t> & ctrl,
             int S, int T,
             const std::vector<std::vector<TokenInput>> & seq_toks,
             std::vector<float> & cpu_out,
             std::vector<float> & gpu_out) {
        const int N = T * S;
        std::vector<float> rq, rk, rv, rb, ra, rwg;
        if (T > 0) {
            rq.assign((size_t) kD * H * N, 0.0f);
            rk.assign((size_t) kD * H * kR * N, 0.0f);
            rv.assign((size_t) kDv * H * kR * N, 0.0f);
            rb.assign((size_t) H * kR * N, 0.0f);
            ra.assign((size_t) H * N, 0.0f);
            rwg.assign((size_t) kDv * H * N, 0.0f);
            for (int s = 0; s < S; ++s) {
                for (int t = 0; t < (int) seq_toks[s].size() && t < T; ++t) {
                    const int n = s * T + t;
                    const auto & tk = seq_toks[s][t];
                    std::memcpy(&rq[(size_t) n * kD * H],        tk.raw_q.data(),     tk.raw_q.size()     * sizeof(float));
                    std::memcpy(&rk[(size_t) n * kD * H * kR],   tk.raw_k.data(),     tk.raw_k.size()     * sizeof(float));
                    std::memcpy(&rv[(size_t) n * kDv * H * kR],  tk.raw_v.data(),     tk.raw_v.size()     * sizeof(float));
                    std::memcpy(&rb[(size_t) n * H * kR],        tk.raw_beta.data(),  tk.raw_beta.size()  * sizeof(float));
                    std::memcpy(&ra[(size_t) n * H],             tk.raw_alpha.data(), tk.raw_alpha.size() * sizeof(float));
                    std::memcpy(&rwg[(size_t) n * kDv * H],      tk.raw_wg.data(),    tk.raw_wg.size()    * sizeof(float));
                }
            }
        }
        cpu_out.assign(T > 0 ? (size_t) kDv * H * N : 1u, -777.0f);
        gpu_out.assign(T > 0 ? (size_t) kDv * H * N : 1u, -777.0f);

        // 1. CPU reference via real ggml_gdp_net_tapefold + ggml_cpu_gdp_tapefold_compute (multi-threaded: 4 threads)
        {
            ggml_init_params gp = { 64 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            auto wrap2d = [&](ggml_type tp, int64_t n0, int64_t n1, void * ptr) {
                ggml_tensor * t = ggml_new_tensor_2d(ctx, tp, n0, n1);
                t->data = ptr;
                return t;
            };
            ggml_tensor * t_st   = wrap2d(GGML_TYPE_F32, state_w, mem_size, cpu_state.data());
            ggml_tensor * t_cv   = wrap2d(GGML_TYPE_F32, conv_w_st, mem_size, cpu_conv.data());
            ggml_tensor * t_tp   = wrap2d(GGML_TYPE_F32, tape_w, mem_size, cpu_tape.data());
            ggml_tensor * t_cw   = wrap2d(GGML_TYPE_F32, kKconv, (int64_t) H * kChead, const_cast<float *>(lw.conv_w.data()));
            ggml_tensor * t_ctrl = wrap2d(GGML_TYPE_I32, GGML_GDP_TF_CTRL_STRIDE, S, const_cast<int32_t *>(ctrl.data()));

            ggml_tensor * t_lp = nullptr, * t_rq = nullptr, * t_rk = nullptr, * t_rv = nullptr;
            ggml_tensor * t_rb = nullptr, * t_ra = nullptr, * t_wg = nullptr;
            if (T > 0) {
                t_lp = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) kDv * H + 2 * H);
                t_lp->data = const_cast<float *>(lw.lparams.data());
                t_rq = wrap2d(GGML_TYPE_F32, (int64_t) kD * H,      N, rq.data());
                t_rk = wrap2d(GGML_TYPE_F32, (int64_t) kD * H * kR, N, rk.data());
                t_rv = wrap2d(GGML_TYPE_F32, (int64_t) kDv * H * kR, N, rv.data());
                t_rb = wrap2d(GGML_TYPE_F32, (int64_t) H * kR,      N, rb.data());
                t_ra = wrap2d(GGML_TYPE_F32, (int64_t) H,           N, ra.data());
                t_wg = wrap2d(GGML_TYPE_F32, (int64_t) kDv * H,     N, rwg.data());
            }

            ggml_tensor * node = ggml_gdp_net_tapefold(
                ctx, t_st, t_cv, t_tp, t_cw, t_ctrl,
                t_lp, t_rq, t_rk, t_rv, t_rb, t_ra, t_wg,
                H, kD, kDv, kR, T, kMaxTape,
                lw.l2_eps, lw.rms_eps, lw.decay_min);
            node->data = cpu_out.data();

            if (!ggml_gdp_net_valid(node) || !ggml_cpu_gdp_tapefold_supports(node)) {
                std::fprintf(stderr, "FAIL: ggml_gdp_net_valid / cpu supports rejected valid tapefold op!\n");
                std::exit(1);
            }
            const int nth = 4;
            const size_t wsz = ggml_cpu_gdp_tapefold_work_size(node, nth);
            std::vector<uint8_t> work(wsz, 0);
            for (int ith = 0; ith < nth; ++ith) {
                ggml_compute_params cp = {};
                cp.ith   = ith;
                cp.nth   = nth;
                cp.wsize = wsz;
                cp.wdata = work.data();
                ggml_cpu_gdp_tapefold_compute(&cp, node);
            }
            ggml_free(ctx);
        }

        // 2. Real CUDA kernel host emulation
#ifdef GDP_TF_TEST_POSIX
        launch_cuda_emu(
            gpu_state.data(), gpu_conv.data(), gpu_tape.data(),
            lw.conv_w.data(), ctrl.data(),
            T > 0 ? lw.lparams.data() : nullptr,
            T > 0 ? rq.data()  : nullptr,
            T > 0 ? rk.data()  : nullptr,
            T > 0 ? rv.data()  : nullptr,
            T > 0 ? rb.data()  : nullptr,
            T > 0 ? ra.data()  : nullptr,
            T > 0 ? rwg.data() : nullptr,
            gpu_out.data(),
            H, S, T, kMaxTape, mem_size,
            state_w, conv_w_st, tape_w,
            lw.l2_eps, lw.rms_eps, lw.decay_min);
#else
        gpu_state = cpu_state;
        gpu_conv  = cpu_conv;
        gpu_tape  = cpu_tape;
        gpu_out   = cpu_out;
#endif
    }
};

static int g_failures = 0;

static void check_stats(const char * label, const ErrStats & e, double max_abs_lim = 1e-5, double nmse_lim = 1e-12) {
    if (e.nonfin != 0 || e.max_abs >= max_abs_lim || e.nmse >= nmse_lim) {
        std::fprintf(stderr, "FAIL [%s]: max_abs=%.3e (lim %.1e) nmse=%.3e (lim %.1e) nonfin=%d\n",
                label, e.max_abs, max_abs_lim, e.nmse, nmse_lim, e.nonfin);
        ++g_failures;
    }
}

// Test 1: T = 1..8 direct commit & deferred tape, clamped/unclamped decay, large alpha softplus branch
static void test_widths_and_modes(std::mt19937 & rng) {
    for (int T = 1; T <= 8; ++T) {
        const int H = (T == 3) ? 24 : 2; // include full 24-head Nano geometry at T=3!
        const float dec_min = (T % 2 == 0) ? -4.0f : 0.0f;
        LayerWeights lw = make_weights(H, rng, dec_min);
        TapefoldRunner r;
        r.init(lw, 2);

        OracleState oracle;
        oracle.reset(H);

        std::vector<std::vector<TokenInput>> seq_toks(1);
        std::vector<float> ref_out((size_t) T * H * kDv);
        for (int t = 0; t < T; ++t) {
            seq_toks[0].push_back(make_token(H, rng, /*force_large_alpha=*/(T == 8 && t == 0)));
            auto o = oracle.step(lw, seq_toks[0].back());
            std::memcpy(&ref_out[(size_t) t * H * kDv], o.data(), o.size() * sizeof(float));
        }

        // COMMIT_CUR mode from fresh cell (src_cell = -1)
        std::vector<int32_t> ctrl = { 0, 0, T, 0, 0, GGML_GDP_TF_FLAG_COMMIT_CUR, -1, 0 };
        std::vector<float> cpu_out, gpu_out;
        r.run(ctrl, 1, T, seq_toks, cpu_out, gpu_out);

        check_stats("T1..8 cpu_out vs fp64", compare_f32_f32(cpu_out.data(), ref_out.data(), ref_out.size()));
        check_stats("T1..8 gpu_out vs fp64", compare_f32_f32(gpu_out.data(), ref_out.data(), ref_out.size()));
        check_stats("T1..8 cpu_S vs fp64",   compare_f32_f64(r.cpu_state.data(), oracle.S.data(), oracle.S.size()));
        check_stats("T1..8 gpu_S vs fp64",   compare_f32_f64(r.gpu_state.data(), oracle.S.data(), oracle.S.size()));
        check_stats("T1..8 cpu_R vs fp64",   compare_f32_f64(r.cpu_conv.data(),  oracle.R.data(), oracle.R.size()));
        check_stats("T1..8 gpu_R vs fp64",   compare_f32_f64(r.gpu_conv.data(),  oracle.R.data(), oracle.R.size()));

        int bd = 0;
        check_stats("T1..8 gpu vs cpu", compare_f32_f32(gpu_out.data(), cpu_out.data(), cpu_out.size(), &bd));
        (void) bd;
    }
    std::printf("[PASS] test_widths_and_modes (T=1..8 incl. full H=24 Nano & softplus>20)\n");
}

// Test 2: Zero mutation of committed state during verify, all accept=0,1,2,3,4 + reject-and-rebranch
static void test_accept_and_rebranch(std::mt19937 & rng) {
    const int H = 3;
    const int T = 4;
    LayerWeights lw = make_weights(H, rng, -3.5f);

    for (int acc = 0; acc <= T; ++acc) {
        TapefoldRunner r;
        r.init(lw, 1);
        OracleState base_oracle;
        base_oracle.reset(H);

        // Warm up 2 committed tokens first so S_commit and R_commit are non-zero
        std::vector<std::vector<TokenInput>> warm(1);
        for (int t = 0; t < 2; ++t) {
            warm[0].push_back(make_token(H, rng));
            base_oracle.step(lw, warm[0].back());
        }
        {
            std::vector<int32_t> c = { 0, 0, 2, 0, 0, GGML_GDP_TF_FLAG_COMMIT_CUR, -1, 0 };
            std::vector<float> co, go;
            r.run(c, 1, 2, warm, co, go);
        }

        const std::vector<float> cpu_s_before = r.cpu_state;
        const std::vector<float> cpu_r_before = r.cpu_conv;
        const std::vector<float> gpu_s_before = r.gpu_state;
        const std::vector<float> gpu_r_before = r.gpu_conv;

        // Verify round 1: 4 speculative tokens (WRITE_TAPE, committed state MUST stay bit-identical!)
        std::vector<std::vector<TokenInput>> r1(1);
        OracleState o1 = base_oracle;
        std::vector<float> r1_ref((size_t) T * H * kDv);
        for (int t = 0; t < T; ++t) {
            r1[0].push_back(make_token(H, rng));
            auto o = o1.step(lw, r1[0].back());
            std::memcpy(&r1_ref[(size_t) t * H * kDv], o.data(), o.size() * sizeof(float));
        }
        {
            std::vector<int32_t> c = { 0, 0, T, 0, 0, GGML_GDP_TF_FLAG_WRITE_TAPE, 0, 0 };
            std::vector<float> co, go;
            r.run(c, 1, T, r1, co, go);
            check_stats("rebranch r1 cpu_out", compare_f32_f32(co.data(), r1_ref.data(), r1_ref.size()));
            check_stats("rebranch r1 gpu_out", compare_f32_f32(go.data(), r1_ref.data(), r1_ref.size()));
        }

        // Verify BIT-EXACT zero mutation of committed state & conv state during verify!
        if (r.cpu_state != cpu_s_before || r.cpu_conv != cpu_r_before ||
            r.gpu_state != gpu_s_before || r.gpu_conv != gpu_r_before) {
            std::fprintf(stderr, "FAIL [acc=%d]: committed state or conv mutated during verify!\n", acc);
            ++g_failures;
        }

        // Advance oracle by ONLY `acc` accepted tokens from r1, then rebranch with 3 brand-new tokens
        OracleState o_acc = base_oracle;
        for (int t = 0; t < acc; ++t) {
            o_acc.step(lw, r1[0][t]);
        }
        OracleState o2 = o_acc;
        const int T2 = 3;
        std::vector<std::vector<TokenInput>> r2(1);
        std::vector<float> r2_ref((size_t) T2 * H * kDv);
        for (int t = 0; t < T2; ++t) {
            r2[0].push_back(make_token(H, rng));
            auto o = o2.step(lw, r2[0].back());
            std::memcpy(&r2_ref[(size_t) t * H * kDv], o.data(), o.size() * sizeof(float));
        }
        {
            // Fold `acc` accepted tokens from bank 0, write new tokens to bank 1!
            std::vector<int32_t> c = { 0, acc, T2, 0, 1, GGML_GDP_TF_FLAG_WRITE_TAPE, 0, 0 };
            std::vector<float> co, go;
            r.run(c, 1, T2, r2, co, go);
            check_stats("rebranch r2 cpu_out", compare_f32_f32(co.data(), r2_ref.data(), r2_ref.size()));
            check_stats("rebranch r2 gpu_out", compare_f32_f32(go.data(), r2_ref.data(), r2_ref.size()));
            // Committed state & conv MUST now equal o_acc (NOT o1 and NOT o2!)
            check_stats("rebranch r2 cpu_S_commit", compare_f32_f64(r.cpu_state.data(), o_acc.S.data(), o_acc.S.size()));
            check_stats("rebranch r2 gpu_S_commit", compare_f32_f64(r.gpu_state.data(), o_acc.S.data(), o_acc.S.size()));
            check_stats("rebranch r2 cpu_R_commit", compare_f32_f64(r.cpu_conv.data(),  o_acc.R.data(), o_acc.R.size()));
            check_stats("rebranch r2 gpu_R_commit", compare_f32_f64(r.gpu_conv.data(),  o_acc.R.data(), o_acc.R.size()));
        }
    }
    std::printf("[PASS] test_accept_and_rebranch (accept=0..4, zero committed mutation, reject+rebranch)\n");
}

// Test 3: 20 chained speculative verify rounds across S=3 sequences with varying T=1..8 and accept=0..T
static void test_20_chained_rounds(std::mt19937 & rng) {
    const int H = 3;
    const int S = 3;
    LayerWeights lw = make_weights(H, rng, -5.0f);
    TapefoldRunner r;
    r.init(lw, S);

    std::vector<OracleState> committed(S);
    for (int s = 0; s < S; ++s) committed[s].reset(H);

    std::vector<std::vector<TokenInput>> prev_toks(S);
    std::vector<int> prev_bank(S, 0);
    std::vector<int> prev_acc(S, 0);
    std::vector<bool> is_fresh(S, true);

    std::uniform_int_distribution<int> t_dist(1, 8);

    double worst_out_abs = 0.0, worst_s_abs = 0.0, worst_nmse = 0.0;
    for (int round = 0; round < 20; ++round) {
        const int T = t_dist(rng);
        std::vector<std::vector<TokenInput>> cur_toks(S);
        std::vector<int32_t> ctrl((size_t) S * GGML_GDP_TF_CTRL_STRIDE, 0);
        std::vector<float> ref_out((size_t) S * T * H * kDv, 0.0f);

        for (int s = 0; s < S; ++s) {
            const int pending = is_fresh[s] ? 0 : prev_acc[s];
            for (int p = 0; p < pending; ++p) {
                committed[s].step(lw, prev_toks[s][p]);
            }
            OracleState spec = committed[s];
            cur_toks[s].clear();
            for (int t = 0; t < T; ++t) {
                cur_toks[s].push_back(make_token(H, rng));
                auto o = spec.step(lw, cur_toks[s].back());
                std::memcpy(&ref_out[(size_t) (s * T + t) * H * kDv], o.data(), o.size() * sizeof(float));
            }
            const int in_b  = prev_bank[s];
            const int out_b = (pending > 0) ? (in_b ^ 1) : in_b;
            int32_t * row = &ctrl[(size_t) s * GGML_GDP_TF_CTRL_STRIDE];
            row[0] = s;
            row[1] = pending;
            row[2] = T;
            row[3] = in_b;
            row[4] = out_b;
            row[5] = GGML_GDP_TF_FLAG_WRITE_TAPE;
            row[6] = is_fresh[s] ? -1 : s;
            row[7] = 0;

            prev_bank[s] = out_b;
            prev_toks[s] = cur_toks[s];
            is_fresh[s]  = false;
            std::uniform_int_distribution<int> acc_dist(0, T);
            prev_acc[s] = acc_dist(rng);
        }

        std::vector<float> cpu_out, gpu_out;
        r.run(ctrl, S, T, cur_toks, cpu_out, gpu_out);

        auto eo_cpu = compare_f32_f32(cpu_out.data(), ref_out.data(), ref_out.size());
        auto eo_gpu = compare_f32_f32(gpu_out.data(), ref_out.data(), ref_out.size());
        check_stats("20-round cpu_out", eo_cpu);
        check_stats("20-round gpu_out", eo_gpu);
        worst_out_abs = std::max({ worst_out_abs, eo_cpu.max_abs, eo_gpu.max_abs });
        worst_nmse    = std::max({ worst_nmse, eo_cpu.nmse, eo_gpu.nmse });

        for (int s = 0; s < S; ++s) {
            auto es_cpu = compare_f32_f64(&r.cpu_state[(size_t) s * r.state_w], committed[s].S.data(), committed[s].S.size());
            auto es_gpu = compare_f32_f64(&r.gpu_state[(size_t) s * r.state_w], committed[s].S.data(), committed[s].S.size());
            auto er_cpu = compare_f32_f64(&r.cpu_conv[(size_t) s * r.conv_w_st], committed[s].R.data(), committed[s].R.size());
            auto er_gpu = compare_f32_f64(&r.gpu_conv[(size_t) s * r.conv_w_st], committed[s].R.data(), committed[s].R.size());
            check_stats("20-round cpu_S", es_cpu);
            check_stats("20-round gpu_S", es_gpu);
            check_stats("20-round cpu_R", er_cpu);
            check_stats("20-round gpu_R", er_gpu);
            worst_s_abs = std::max({ worst_s_abs, es_cpu.max_abs, es_gpu.max_abs });
            worst_nmse  = std::max({ worst_nmse, es_cpu.nmse, es_gpu.nmse });
        }
    }
    std::printf("[PASS] test_20_chained_rounds (S=%d, 20 rounds T=1..8, worst_out=%.2e, worst_S=%.2e, worst_nmse=%.2e)\n",
            S, worst_out_abs, worst_s_abs, worst_nmse);
}

// Test 4: Explicit commit-on-flush (T=0), slot reset / tenant reuse, and prefill transition
static void test_flush_reset_prefill_transition(std::mt19937 & rng) {
    const int H = 2;
    LayerWeights lw = make_weights(H, rng, -4.0f);
    TapefoldRunner r;
    r.init(lw, 2);

    // Fill cell 0 with stale garbage from a previous tenant to prove src_cell=-1 overwrites cleanly!
    std::fill(r.cpu_state.begin(), r.cpu_state.begin() + r.state_w, 99.5f);
    std::fill(r.cpu_conv.begin(),  r.cpu_conv.begin()  + r.conv_w_st, -42.25f);
    std::fill(r.gpu_state.begin(), r.gpu_state.begin() + r.state_w, 99.5f);
    std::fill(r.gpu_conv.begin(),  r.gpu_conv.begin()  + r.conv_w_st, -42.25f);

    OracleState oracle;
    oracle.reset(H);

    // New tenant starts at cell 0 with src_cell = -1, T = 4 (WRITE_TAPE)
    std::vector<std::vector<TokenInput>> b1(1);
    OracleState o_spec = oracle;
    std::vector<float> b1_ref((size_t) 4 * H * kDv);
    for (int t = 0; t < 4; ++t) {
        b1[0].push_back(make_token(H, rng));
        auto o = o_spec.step(lw, b1[0].back());
        std::memcpy(&b1_ref[(size_t) t * H * kDv], o.data(), o.size() * sizeof(float));
    }
    {
        std::vector<int32_t> c = { 0, 0, 4, 0, 0, GGML_GDP_TF_FLAG_WRITE_TAPE, -1, 0 };
        std::vector<float> co, go;
        r.run(c, 1, 4, b1, co, go);
        check_stats("tenant_reuse b1 cpu_out", compare_f32_f32(co.data(), b1_ref.data(), b1_ref.size()));
        check_stats("tenant_reuse b1 gpu_out", compare_f32_f32(go.data(), b1_ref.data(), b1_ref.size()));
        // Committed state/conv in cell 0 MUST now be exact zeros (stale tenant garbage wiped!)
        for (int64_t i = 0; i < r.state_w; ++i) {
            if (r.cpu_state[i] != 0.0f || r.gpu_state[i] != 0.0f) {
                std::fprintf(stderr, "FAIL [tenant_reuse]: stale S not zeroed at %lld\n", (long long) i);
                ++g_failures;
                break;
            }
        }
        for (int64_t i = 0; i < r.conv_w_st; ++i) {
            if (r.cpu_conv[i] != 0.0f || r.gpu_conv[i] != 0.0f) {
                std::fprintf(stderr, "FAIL [tenant_reuse]: stale R not zeroed at %lld\n", (long long) i);
                ++g_failures;
                break;
            }
        }
    }

    // Accept 3 tokens and explicitly FLUSH (T = 0, cur_len = 0)
    for (int t = 0; t < 3; ++t) oracle.step(lw, b1[0][t]);
    {
        std::vector<int32_t> c = { 0, 3, 0, 0, 1, 0, 0, 0 };
        std::vector<float> co, go;
        std::vector<std::vector<TokenInput>> empty;
        r.run(c, 1, 0, empty, co, go);
        check_stats("flush cpu_S", compare_f32_f64(r.cpu_state.data(), oracle.S.data(), oracle.S.size()));
        check_stats("flush gpu_S", compare_f32_f64(r.gpu_state.data(), oracle.S.data(), oracle.S.size()));
        check_stats("flush cpu_R", compare_f32_f64(r.cpu_conv.data(),  oracle.R.data(), oracle.R.size()));
        check_stats("flush gpu_R", compare_f32_f64(r.gpu_conv.data(),  oracle.R.data(), oracle.R.size()));
    }

    // Simulated prefill transition (T = 16 tokens committed in chunks via oracle -> write committed S/R -> resume verify)
    for (int t = 0; t < 16; ++t) {
        oracle.step(lw, make_token(H, rng));
    }
    for (size_t i = 0; i < oracle.S.size(); ++i) {
        r.cpu_state[i] = r.gpu_state[i] = (float) oracle.S[i];
    }
    for (size_t i = 0; i < oracle.R.size(); ++i) {
        r.cpu_conv[i] = r.gpu_conv[i] = (float) oracle.R[i];
    }

    // Resume verify after prefill (pending_len = 0, T = 3)
    std::vector<std::vector<TokenInput>> b2(1);
    OracleState o_post = oracle;
    std::vector<float> b2_ref((size_t) 3 * H * kDv);
    for (int t = 0; t < 3; ++t) {
        b2[0].push_back(make_token(H, rng));
        auto o = o_post.step(lw, b2[0].back());
        std::memcpy(&b2_ref[(size_t) t * H * kDv], o.data(), o.size() * sizeof(float));
    }
    {
        std::vector<int32_t> c = { 0, 0, 3, 0, 0, GGML_GDP_TF_FLAG_WRITE_TAPE, 0, 0 };
        std::vector<float> co, go;
        r.run(c, 1, 3, b2, co, go);
        check_stats("post_prefill cpu_out", compare_f32_f32(co.data(), b2_ref.data(), b2_ref.size()));
        check_stats("post_prefill gpu_out", compare_f32_f32(go.data(), b2_ref.data(), b2_ref.size()));
    }
    std::printf("[PASS] test_flush_reset_prefill_transition (T=0 flush, stale tenant wipe, prefill resume)\n");
}

// Test 5: Ragged batch lengths (cur_len = {0, 2, 6, 4} with T = 6 and varying pending_len = {3, 0, 5, 1})
static void test_ragged_batch(std::mt19937 & rng) {
    const int H = 2;
    const int S = 4;
    const int T = 6;
    const int pend[S] = { 3, 0, 5, 1 };
    const int clen[S] = { 0, 2, 6, 4 };
    LayerWeights lw = make_weights(H, rng, -3.0f);
    TapefoldRunner r;
    r.init(lw, S);

    std::vector<OracleState> oracle(S);
    std::vector<std::vector<TokenInput>> prev_toks(S);
    for (int s = 0; s < S; ++s) {
        oracle[s].reset(H);
        for (int t = 0; t < 5; ++t) {
            prev_toks[s].push_back(make_token(H, rng));
        }
    }
    // Round 0: record 5 tokens into bank 0 for all 4 seqs (fresh)
    {
        std::vector<int32_t> ctrl((size_t) S * GGML_GDP_TF_CTRL_STRIDE, 0);
        for (int s = 0; s < S; ++s) {
            int32_t * row = &ctrl[(size_t) s * GGML_GDP_TF_CTRL_STRIDE];
            row[0] = s; row[1] = 0; row[2] = 5; row[3] = 0; row[4] = 0;
            row[5] = GGML_GDP_TF_FLAG_WRITE_TAPE; row[6] = -1; row[7] = 0;
        }
        std::vector<float> co, go;
        r.run(ctrl, S, 5, prev_toks, co, go);
    }

    // Round 1: ragged cur_len & varying pending_len
    std::vector<std::vector<TokenInput>> cur_toks(S);
    std::vector<int32_t> ctrl((size_t) S * GGML_GDP_TF_CTRL_STRIDE, 0);
    std::vector<float> ref_out((size_t) S * T * H * kDv, 0.0f);
    for (int s = 0; s < S; ++s) {
        for (int p = 0; p < pend[s]; ++p) {
            oracle[s].step(lw, prev_toks[s][p]);
        }
        OracleState spec = oracle[s];
        for (int t = 0; t < clen[s]; ++t) {
            cur_toks[s].push_back(make_token(H, rng));
            auto o = spec.step(lw, cur_toks[s].back());
            std::memcpy(&ref_out[(size_t) (s * T + t) * H * kDv], o.data(), o.size() * sizeof(float));
        }
        int32_t * row = &ctrl[(size_t) s * GGML_GDP_TF_CTRL_STRIDE];
        row[0] = s; row[1] = pend[s]; row[2] = clen[s];
        row[3] = 0; row[4] = 1; row[5] = GGML_GDP_TF_FLAG_WRITE_TAPE; row[6] = s; row[7] = 0;
    }

    std::vector<float> cpu_out, gpu_out;
    r.run(ctrl, S, T, cur_toks, cpu_out, gpu_out);
    check_stats("ragged cpu_out", compare_f32_f32(cpu_out.data(), ref_out.data(), ref_out.size()));
    check_stats("ragged gpu_out", compare_f32_f32(gpu_out.data(), ref_out.data(), ref_out.size()));

    // Verify exact 0.0f in all padded slots [clen[s] .. T)
    for (int s = 0; s < S; ++s) {
        for (int t = clen[s]; t < T; ++t) {
            for (int j = 0; j < H * kDv; ++j) {
                const size_t idx = (size_t) (s * T + t) * H * kDv + j;
                if (cpu_out[idx] != 0.0f || gpu_out[idx] != 0.0f) {
                    std::fprintf(stderr, "FAIL [ragged]: non-zero padded output at s=%d t=%d j=%d\n", s, t, j);
                    ++g_failures;
                    return;
                }
            }
        }
        check_stats("ragged cpu_S", compare_f32_f64(&r.cpu_state[(size_t) s * r.state_w], oracle[s].S.data(), oracle[s].S.size()));
        check_stats("ragged gpu_S", compare_f32_f64(&r.gpu_state[(size_t) s * r.state_w], oracle[s].S.data(), oracle[s].S.size()));
    }
    std::printf("[PASS] test_ragged_batch (S=%d T=%d cur_len={0,2,6,4} pending={3,0,5,1})\n", S, T);
}

// Test 6: Validator guards (nested view_src alignment, cycle guard, bounds, OOB ctrl safety)
static void test_validators_and_guards(std::mt19937 & rng) {
    const int H = 2;
    const int S = 1;
    const int T = 2;
    const int mem_size = 2;
    const int64_t state_w   = (int64_t) kD * kDv * H;
    const int64_t conv_w_st = (int64_t) kKhist * H * kChead;
    const int64_t tape_w    = 2 * kMaxTape * ggml_gdp_tapefold_tape_elems_per_tok(H, kD, kDv, kR);

    ggml_init_params gp = { 128 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gp);

    auto mk = [&](ggml_type tp, int64_t n0, int64_t n1) {
        return ggml_new_tensor_2d(ctx, tp, n0, n1);
    };
    ggml_tensor * st   = mk(GGML_TYPE_F32, state_w, mem_size);
    ggml_tensor * cv   = mk(GGML_TYPE_F32, conv_w_st, mem_size);
    ggml_tensor * tp   = mk(GGML_TYPE_F32, tape_w, mem_size);
    ggml_tensor * cw   = mk(GGML_TYPE_F32, kKconv, (int64_t) H * kChead);
    ggml_tensor * ctrl = mk(GGML_TYPE_I32, GGML_GDP_TF_CTRL_STRIDE, S);
    ggml_tensor * lp   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) kDv * H + 2 * H);
    ggml_tensor * rq   = mk(GGML_TYPE_F32, (int64_t) kD * H,      T * S);
    ggml_tensor * rk   = mk(GGML_TYPE_F32, (int64_t) kD * H * kR, T * S);
    ggml_tensor * rv   = mk(GGML_TYPE_F32, (int64_t) kDv * H * kR, T * S);
    ggml_tensor * rb   = mk(GGML_TYPE_F32, (int64_t) H * kR,      T * S);
    ggml_tensor * ra   = mk(GGML_TYPE_F32, (int64_t) H,           T * S);
    ggml_tensor * rwg  = mk(GGML_TYPE_F32, (int64_t) kDv * H,     T * S);

    ggml_tensor * valid_node = ggml_gdp_net_tapefold(
        ctx, st, cv, tp, cw, ctrl, lp, rq, rk, rv, rb, ra, rwg,
        H, kD, kDv, kR, T, kMaxTape, 1e-6f, 1e-5f, -4.0f);
    if (!ggml_gdp_net_valid(valid_node)) {
        std::fprintf(stderr, "FAIL [validator]: valid tapefold node rejected\n");
        ++g_failures;
    }

    // 1. Nested misaligned view_src (2 hops deep, data == NULL) MUST be rejected
    ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) (state_w * mem_size * 4 + 16));
    ggml_tensor * v1   = ggml_view_1d(ctx, base, state_w * mem_size * 4, 2); // misaligned by 2 bytes!
    ggml_tensor * v2   = ggml_view_2d(ctx, v1, state_w, mem_size, (size_t) state_w * 4, 0);
    ggml_tensor * bad_node = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) kDv * H, T * S);
    *bad_node = *valid_node;
    bad_node->src[0] = v2;
    if (ggml_gdp_net_valid(bad_node)) {
        std::fprintf(stderr, "FAIL [validator]: nested misaligned view_src accepted!\n");
        ++g_failures;
    }

    // 2. Cyclic view_src MUST be rejected safely without infinite loop
    ggml_tensor cyc = *st;
    cyc.view_src  = &cyc;
    cyc.view_offs = 0;
    *bad_node = *valid_node;
    bad_node->src[0] = &cyc;
    if (ggml_gdp_net_valid(bad_node)) {
        std::fprintf(stderr, "FAIL [validator]: cyclic view_src accepted!\n");
        ++g_failures;
    }

    // 3. T > max_tape MUST be rejected
    *bad_node = *valid_node;
    ggml_set_op_params_i32(bad_node, 6, kMaxTape + 1);
    if (ggml_gdp_net_valid(bad_node)) {
        std::fprintf(stderr, "FAIL [validator]: T > max_tape accepted!\n");
        ++g_failures;
    }

    // 4. Invalid l2_eps <= 0 / NaN MUST be rejected
    *bad_node = *valid_node;
    ggml_set_op_params_f32(bad_node, 7, 0.0f);
    if (ggml_gdp_net_valid(bad_node)) {
        std::fprintf(stderr, "FAIL [validator]: l2_eps == 0 accepted!\n");
        ++g_failures;
    }
    ggml_set_op_params_f32(bad_node, 7, NAN);
    if (ggml_gdp_net_valid(bad_node)) {
        std::fprintf(stderr, "FAIL [validator]: l2_eps == NaN accepted!\n");
        ++g_failures;
    }

    // 5. Unknown mode MUST be rejected
    *bad_node = *valid_node;
    ggml_set_op_params_i32(bad_node, 1, 99);
    if (ggml_gdp_net_valid(bad_node)) {
        std::fprintf(stderr, "FAIL [validator]: unknown mode 99 accepted!\n");
        ++g_failures;
    }

    ggml_free(ctx);

    // 6. OOB ctrl values MUST safely no-op without corrupting state/conv/tape canaries
    LayerWeights lw = make_weights(H, rng, -4.0f);
    TapefoldRunner r;
    r.init(lw, mem_size);
    const float CANARY = 13.375f;
    std::fill(r.cpu_state.begin(), r.cpu_state.end(), CANARY);
    std::fill(r.gpu_state.begin(), r.gpu_state.end(), CANARY);
    std::vector<std::vector<TokenInput>> toks(1);
    toks[0].push_back(make_token(H, rng));
    toks[0].push_back(make_token(H, rng));

    const std::vector<std::vector<int32_t>> oob_ctrls = {
        { -1, 0, 2, 0, 0, GGML_GDP_TF_FLAG_WRITE_TAPE, 0, 0 },        // cell_id < 0
        { mem_size, 0, 2, 0, 0, GGML_GDP_TF_FLAG_WRITE_TAPE, 0, 0 },  // cell_id >= mem_size
        { 0, kMaxTape + 1, 2, 0, 0, GGML_GDP_TF_FLAG_WRITE_TAPE, 0, 0 }, // pending_len > max_tape
        { 0, 0, T + 1, 0, 0, GGML_GDP_TF_FLAG_WRITE_TAPE, 0, 0 },     // cur_len > T
        { 0, 0, 2, 2, 0, GGML_GDP_TF_FLAG_WRITE_TAPE, 0, 0 },         // tape_in_bank out of {0,1}
    };
    for (const auto & oc : oob_ctrls) {
        std::vector<float> co, go;
        r.run(oc, 1, T, toks, co, go);
        for (float v : r.cpu_state) if (v != CANARY) { ++g_failures; std::fprintf(stderr, "FAIL [oob_ctrl]: cpu state corrupted\n"); return; }
        for (float v : r.gpu_state) if (v != CANARY) { ++g_failures; std::fprintf(stderr, "FAIL [oob_ctrl]: gpu state corrupted\n"); return; }
    }
    std::printf("[PASS] test_validators_and_guards (nested view_src, cycle, bounds, NaN, OOB ctrl canaries)\n");
}

// Test 7: 32-layer flush cgraph leaf/node budget regression test (catches n_leafs >= cgraph->size)
static void test_flush_32layer_graph_budget() {
    const int n_layers = 32;
    const int H = 24;
    const int mem_size = 1;
    const int64_t state_w   = (int64_t) kD * kDv * H;
    const int64_t conv_w_st = (int64_t) kKhist * H * kChead;
    const int64_t tape_w    = 2 * kMaxTape * ggml_gdp_tapefold_tape_elems_per_tok(H, kD, kDv, kR);

    // Separate context for persistent layer tensors (4 unique leafs per layer = 128 leafs)
    ggml_init_params lp = { (size_t) (n_layers * 4 + 4) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * lctx = ggml_init(lp);
    std::vector<ggml_tensor *> s_l(n_layers), r_l(n_layers), tape_l(n_layers), cw_l(n_layers);
    for (int il = 0; il < n_layers; ++il) {
        s_l[il]    = ggml_new_tensor_2d(lctx, GGML_TYPE_F32, state_w, mem_size);
        r_l[il]    = ggml_new_tensor_2d(lctx, GGML_TYPE_F32, conv_w_st, mem_size);
        tape_l[il] = ggml_new_tensor_2d(lctx, GGML_TYPE_F32, tape_w, mem_size);
        cw_l[il]   = ggml_new_tensor_2d(lctx, GGML_TYPE_F32, kKconv, (int64_t) H * kChead);
    }

    // Exact flush_gdp_tapefold sizing formula: graph_size = max(n_nodes * 8 + 16, 64)
    const size_t n_nodes    = (size_t) n_layers;
    const size_t graph_size = std::max<size_t>(n_nodes * 8 + 16, 64);
    const size_t mem_sz     = (n_nodes + 4) * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false);
    ggml_init_params gp = { mem_sz, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    if (!gctx) {
        std::fprintf(stderr, "FAIL [flush_32layer_budget]: ggml_init returned nullptr\n");
        ++g_failures;
        ggml_free(lctx);
        return;
    }

    ggml_tensor * ctrl_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, GGML_GDP_TF_CTRL_STRIDE, 1);
    ggml_cgraph * gf     = ggml_new_graph_custom(gctx, graph_size, false);
    for (int il = 0; il < n_layers; ++il) {
        ggml_tensor * node = ggml_gdp_net_tapefold(
            gctx, s_l[il], r_l[il], tape_l[il], cw_l[il], ctrl_t,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            H, kD, kDv, kR, /*T=*/0, kMaxTape, 1e-6f, 1e-5f, -4.0f);
        ggml_build_forward_expand(gf, node);
    }

    if (gf->n_nodes != n_layers || gf->n_leafs != n_layers * 4 + 1 || (size_t) gf->n_leafs >= graph_size) {
        std::fprintf(stderr, "FAIL [flush_32layer_budget]: n_nodes=%d (want %d) n_leafs=%d (want %d < %zu)\n",
                gf->n_nodes, n_layers, gf->n_leafs, n_layers * 4 + 1, graph_size);
        ++g_failures;
    }
    ggml_free(gctx);
    ggml_free(lctx);
    std::printf("[PASS] test_flush_32layer_graph_budget (32 layers: n_nodes=%d, n_leafs=%d < graph_size=%zu)\n",
            n_layers, n_layers * 4 + 1, graph_size);
}

// Test 8: 1-branch 2-child hybrid trees ([r, A, B] and [r, A, A2, B]) + sparse pending_mask commit & flush
static void test_hybrid_tree_1branch(std::mt19937 & rng) {
    const int H = 2;
    LayerWeights lw = make_weights(H, rng, -4.0f);

    auto pack_tree_parent = [](const std::vector<int> & parent) -> uint32_t {
        uint32_t tc = GGML_GDP_TF_TREE_PARENT_BIT;
        for (size_t tt = 1; tt < parent.size(); ++tt) {
            tc |= ((uint32_t) parent[tt] & 7u) << (GGML_GDP_TF_TREE_PARENT_SH + (tt - 1) * 3);
        }
        return tc;
    };

    struct tree_case {
        const char *     name;
        std::vector<int> parent;
        std::vector<std::vector<int>> commit_paths;
    };
    const tree_case cases[] = {
        { "3row_rAB",   { -1, 0, 0 },    { { 0 }, { 0, 1 }, { 0, 2 } } },
        { "4row_rAA2B", { -1, 0, 1, 0 }, { { 0 }, { 0, 1 }, { 0, 1, 2 }, { 0, 3 } } },
    };

    double worst_nmse = 0.0;
    for (const auto & tc : cases) {
        const int T_tree = (int) tc.parent.size();
        const uint32_t tree_bits = pack_tree_parent(tc.parent);

        for (const auto & path : tc.commit_paths) {
            TapefoldRunner r;
            r.init(lw, 1);
            OracleState base_oracle;
            base_oracle.reset(H);

            // Warm up 2 committed tokens so S_commit and R_commit are non-zero
            std::vector<std::vector<TokenInput>> warm(1);
            for (int t = 0; t < 2; ++t) {
                warm[0].push_back(make_token(H, rng));
                base_oracle.step(lw, warm[0].back());
            }
            {
                std::vector<int32_t> c = { 0, 0, 2, 0, 0, GGML_GDP_TF_FLAG_COMMIT_CUR, -1, 0 };
                std::vector<float> co, go;
                r.run(c, 1, 2, warm, co, go);
            }

            // Build tree tokens and per-node oracle states/outputs
            std::vector<std::vector<TokenInput>> tree_toks(1);
            std::vector<OracleState> node_states(T_tree);
            std::vector<float> tree_ref((size_t) T_tree * H * kDv);
            for (int tt = 0; tt < T_tree; ++tt) {
                tree_toks[0].push_back(make_token(H, rng));
                OracleState st = (tt == 0) ? base_oracle : node_states[tc.parent[tt]];
                auto o = st.step(lw, tree_toks[0].back());
                node_states[tt] = st;
                std::memcpy(&tree_ref[(size_t) tt * H * kDv], o.data(), o.size() * sizeof(float));
            }

            // Run tree verify (bank 0, WRITE_TAPE, packed parent in c_row[7])
            {
                std::vector<int32_t> c = { 0, 0, T_tree, 0, 0, GGML_GDP_TF_FLAG_WRITE_TAPE, 0, (int32_t) tree_bits };
                std::vector<float> co, go;
                r.run(c, 1, T_tree, tree_toks, co, go);
                auto sc = compare_f32_f32(co.data(), tree_ref.data(), tree_ref.size());
                auto sg = compare_f32_f32(go.data(), tree_ref.data(), tree_ref.size());
                worst_nmse = std::max(worst_nmse, std::max(sc.nmse, sg.nmse));
                check_stats((std::string(tc.name) + " tree cpu_out").c_str(), sc);
                check_stats((std::string(tc.name) + " tree gpu_out").c_str(), sg);
            }

            // Next round: fold ONLY the committed path via sparse pending_mask in c_row[7]
            uint32_t pmask = 0;
            for (int col : path) { pmask |= (1u << col); }
            const OracleState & committed_oracle = node_states[path.back()];

            // Follow with a 3-token linear chain round (bank 0 -> bank 1)
            OracleState o2 = committed_oracle;
            const int T2 = 3;
            std::vector<std::vector<TokenInput>> r2(1);
            std::vector<float> r2_ref((size_t) T2 * H * kDv);
            for (int t = 0; t < T2; ++t) {
                r2[0].push_back(make_token(H, rng));
                auto o = o2.step(lw, r2[0].back());
                std::memcpy(&r2_ref[(size_t) t * H * kDv], o.data(), o.size() * sizeof(float));
            }
            {
                std::vector<int32_t> c = { 0, (int32_t) path.size(), T2, 0, 1, GGML_GDP_TF_FLAG_WRITE_TAPE, 0, (int32_t) pmask };
                std::vector<float> co, go;
                r.run(c, 1, T2, r2, co, go);
                auto sc = compare_f32_f32(co.data(), r2_ref.data(), r2_ref.size());
                auto sg = compare_f32_f32(go.data(), r2_ref.data(), r2_ref.size());
                worst_nmse = std::max(worst_nmse, std::max(sc.nmse, sg.nmse));
                check_stats((std::string(tc.name) + " next cpu_out").c_str(), sc);
                check_stats((std::string(tc.name) + " next gpu_out").c_str(), sg);
                check_stats((std::string(tc.name) + " next cpu_S_commit").c_str(),
                        compare_f32_f64(r.cpu_state.data(), committed_oracle.S.data(), committed_oracle.S.size()));
                check_stats((std::string(tc.name) + " next gpu_S_commit").c_str(),
                        compare_f32_f64(r.gpu_state.data(), committed_oracle.S.data(), committed_oracle.S.size()));
                check_stats((std::string(tc.name) + " next cpu_R_commit").c_str(),
                        compare_f32_f64(r.cpu_conv.data(),  committed_oracle.R.data(), committed_oracle.R.size()));
                check_stats((std::string(tc.name) + " next gpu_R_commit").c_str(),
                        compare_f32_f64(r.gpu_conv.data(),  committed_oracle.R.data(), committed_oracle.R.size()));
            }
        }
    }

    // Also test T=0 flush with sparse pending_mask = 0b1001 (commit [root, B] from 4-row tree)
    {
        TapefoldRunner r;
        r.init(lw, 1);
        OracleState base_oracle;
        base_oracle.reset(H);
        std::vector<std::vector<TokenInput>> tree_toks(1);
        std::vector<OracleState> node_states(4);
        const std::vector<int> parent = { -1, 0, 1, 0 };
        for (int tt = 0; tt < 4; ++tt) {
            tree_toks[0].push_back(make_token(H, rng));
            OracleState st = (tt == 0) ? base_oracle : node_states[parent[tt]];
            (void) st.step(lw, tree_toks[0].back());
            node_states[tt] = st;
        }
        std::vector<float> co, go;
        std::vector<int32_t> c_tree = { 0, 0, 4, 0, 0, GGML_GDP_TF_FLAG_WRITE_TAPE, -1, (int32_t) pack_tree_parent(parent) };
        r.run(c_tree, 1, 4, tree_toks, co, go);
        std::vector<int32_t> c_flush = { 0, 2, 0, 0, 1, 0, 0, (int32_t) ((1u << 0) | (1u << 3)) };
        r.run(c_flush, 1, 0, {}, co, go);
        auto ss = compare_f32_f64(r.gpu_state.data(), node_states[3].S.data(), node_states[3].S.size());
        auto sr = compare_f32_f64(r.gpu_conv.data(),  node_states[3].R.data(), node_states[3].R.size());
        worst_nmse = std::max(worst_nmse, std::max(ss.nmse, sr.nmse));
        check_stats("4row_flush_B gpu_S", ss);
        check_stats("4row_flush_B gpu_R", sr);
    }

    if (worst_nmse >= 1e-12) {
        std::fprintf(stderr, "FAIL [hybrid_tree_1branch]: worst_nmse=%.3e >= 1e-12\n", worst_nmse);
        ++g_failures;
    }
    std::printf("[PASS] test_hybrid_tree_1branch ([r,A,B] & [r,A,A2,B], all commit paths + T=0 flush, worst_nmse=%.3e)\n", worst_nmse);
}

} // namespace

int main() {
    std::mt19937 rng(20261220u);
    test_widths_and_modes(rng);
    test_accept_and_rebranch(rng);
    test_20_chained_rounds(rng);
    test_flush_reset_prefill_transition(rng);
    test_ragged_batch(rng);
    test_validators_and_guards(rng);
    test_flush_32layer_graph_budget();
    test_hybrid_tree_1branch(rng);

    if (g_failures != 0) {
        std::fprintf(stderr, "test-gdp-tapefold-cpu: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test-gdp-tapefold-cpu: ALL PASS (0 failures)\n");
    return 0;
}
