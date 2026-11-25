// AIPLUSBENCH v3 (3bf3b902a): v2 harness minus s8 l2tiled, plus launch_gemm_s8_lowreg auto (2-stage guard + STAGES=3).
// was AIPLUSBENCH v2: Gemini AI+ Turbo v2 (exp/aiplus-turbo 32f730e5d): ampere_mmv_turbo via its own launch_ampere_mmv_turbo,
// AIT3 WROW drop-in (XPERM=false on plain activations) and XPERM=true, launch_prefill_l2_tiled, gemm_s8_lowreg (dense + ID).
// Base: AIPLUSBENCH v1 harness (correctness + per-call speed of ampere_mmv_turbo, 15d7b1cd7)
// against the kernels the rc/v0.7.3 dispatch (ai4.cu) picks by default on an 82-SM sm_86 card.
//
// rc default (no env), traced from ai4.cu:
//   dense AIT4_U / AIT3_U, K % 256 == 0 (FEWPORT ports off, AI23_TUNED off, AMPERE_MMV off):
//     N <= 8  -> ai4k::launch_mmv<2, 6, true, LAY, XSH>                   (ai4_mm_kernels default branch)
//     9..511  -> ai23_launch_gemm<64, 3, 4, LAY, XSH> = ai4k::launch_gemm  (ai4_mm_kernels last branch)
//   MUL_MAT_ID AIT4_U, 128 experts top-8, N <= 32: aikern direct route (ai4_mmvid_route true), N >= 4 -> SPW:
//     ai4k::launch_mmvr<LAY, XSH, ID=1, KT=0, 2, 4, 6, DIRECT=1, 0, 1, 1, 0, SPW=1>, direct_zero = 1 (ai4_spw_try)
//     N < 4 -> launch_mmvr<..., 2, 4, 6, DIRECT=1> (not benched here)
// off-by-default comparator (GGML_CUDA_AI4_AMPERE_MMV=1): ai4k::launch_ampere_mmv<BN, LAY, XSH, ID, WARPS>
//   (this tree's ai4-ampere.cuh = Gemini's zero-static-smem patch), BN = 8/16/32, WARPS = 8 if BN == 8 && K >= 1024, else 4;
//   ID uses ids_helper routing with bn = BN.
// turbo: ai4_turbo::ampere_mmv_turbo<BN, MODE, XSH, ID, 4, MINB>, grid (M/16, tiles), smem turbo_mmv_smem_bytes;
//   ID uses ids_helper routing with bn = BN (timed together with the kernel).
//   AIT3 WROW decodes tile 4j+t as one whole row, so its activations must be in the XPERM order (quantize XPERM=1):
//   arm "turbo3w-std" feeds the plain order (expected wrong), "turbo3w-xperm" the XPERM order.
//
// Weights: random tile bytes (any bit pattern is a valid tail-biting trellis stream) + finite fp16 row scales.
// Activations: N(0,1) f32, rotated + int8 quantized by the production quantizers. Dense weights rotate over enough
// copies (>= 96 MiB) that every call reads from DRAM, as in a decode step; expert stacks are 128 experts (175-350 MiB).
#include "ai4-ampere.cuh"
#include "ai4-turbo.cuh"

#include <algorithm>
#include <cmath>
#include <functional>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) CUDA_CHECK_AI4K(x)

using namespace ai4k;
using ai4_turbo::ampere_mmv_turbo;
using ai4_turbo::turbo_mmv_smem_bytes;
using ai4_turbo::MODE_AIT4_S8;
using ai4_turbo::MODE_AIT3_S8_WROW;

static int g_sms = 0;
static int g_iters = 200;

static int bn_of(int N) { return N <= 8 ? 8 : N <= 16 ? 16 : 32; }

// ---------------------------------------------------------------- rc MoE default: grouped resident SPW (copied verbatim
// from ai4.cu, identical in rc/v0.7.3; ai4_table_grouped_try launches it for N >= 2 with no env vars)

// Each eighth occurrence owns the following <=8 matching routes. Scan immutable inputs,
// including the native-ID map on the first projection, never another CTA's route_ids stores.
static __device__ __forceinline__ void moe_mixed_group(const ai4k::idmap & idm, int h, ai4k::mmvr_group & group) {
    if (gridDim.z == 1) {
        // Decode top-k IDs are normally unique; duplicates remain independent, as before.
        if (threadIdx.x == 0) {
            group.n = 1;
            group.rows[0] = blockIdx.y % idm.direct_ne11;
            group.cols[0] = blockIdx.y;
        }
        __syncthreads();
        return;
    }
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        const int own = (int) blockIdx.z*idm.direct_n_used + blockIdx.y;
        const int routes = (int) gridDim.z*idm.direct_n_used;
        const unsigned lower_lanes = (1u << lane) - 1u;
        int before = 0, count = 0;
        for (int first = 0; first < routes; first += 32) {
            const int route = first + lane;
            int slot = -1;
            if (route < routes) {
                const int u = route % idm.direct_n_used, t = route / idm.direct_n_used;
                const int native = *(const int *) (idm.direct_ids + u*idm.direct_nb0 + t*idm.direct_nb1);
                slot = idm.direct_map ?
                        (native >= 0 && native < idm.direct_map_size ? (int) idm.direct_map[native] : -1) : native;
            }
            const unsigned matches = __ballot_sync(0xffffffffu, slot == h);
            const unsigned prior = __ballot_sync(0xffffffffu, slot == h && route < own);
            before += __popc(prior);
            if (first + 32 <= own) {
                continue;
            }
            if (before % ai4k::MMV_ID_BN != 0) {
                break;
            }
            const unsigned following = matches & ~prior;
            const int index = count + __popc(following & lower_lanes);
            if ((following & (1u << lane)) && index < ai4k::MMV_ID_BN) {
                const int u = route % idm.direct_n_used, t = route / idm.direct_n_used;
                group.rows[index] = t*idm.direct_ne11 + u % idm.direct_ne11;
                group.cols[index] = route;
            }
            count += __popc(following);
            if (count >= ai4k::MMV_ID_BN) {
                break;
            }
        }
        if (lane == 0) {
            group.n = min(count, ai4k::MMV_ID_BN);
        }
    }
    __syncthreads();
}

// fork AIPFIX D7: the slab-per-warp direct GEMV over cached AI+ experts (slot table), with the routes that picked the
// same expert in one block (up to MMV_ID_BN columns per weight read, as the bank's grouped hot path). Every column
// keeps the direct SPW K order, so the outputs are the ungrouped launch's bits. Filters, the paired second projection
// (upper half of x) and the fused SwiGLU work as in mmvr. GGML_MOE_CACHE_AI_GROUP=0 opts out.
template <int LAY, int XSH, int KT>
static __global__ void __launch_bounds__(128, 6) ai4_table_grouped(const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xs, float * Y, int M, int K, const ai4k::idmap idm) {
    constexpr int WARPS = 4;
    const bool second = idm.table2 && (int) blockIdx.x >= (int) gridDim.x/2;
    const int bx = (int) blockIdx.x - (second ? (int) gridDim.x/2 : 0);
    ai4k::idmap m = idm;
    float * y = Y;
    if (idm.table2) {
        m.table = second ? idm.table2 : idm.table;
        m.filter = second ? idm.filter2 : idm.filter;
        m.glu_pfilter = second ? idm.filter : idm.filter2;
        m.glu_prev = second ? idm.glu_prev : idm.glu_prev2;
        y = second ? idm.y2 : Y;
    }
    const int lane = threadIdx.x & 31;
    const int slab = bx*WARPS + (int) (threadIdx.x >> 5);
    const int u = blockIdx.y, t = blockIdx.z;
    const int64_t col = (int64_t) t*idm.direct_n_used + u;
    // every route clears its own tile in the other bank, filtered or not (mmvr does the same before its filter)
    if (m.glu && lane == 0 && slab < M/16) {
        ai4k::g_ai4k_glu_count[(m.filter_val ? ai4k::GLU_PAIR_TILES : 0) + col*(M/16) + slab] = 0;
    }
    const int e = *(const int *) (idm.direct_ids + u*idm.direct_nb0 + t*idm.direct_nb1);
    if (e < 0 || e >= idm.direct_n_expert) {
        if (idm.direct_zero && lane < 16 && slab < M/16) {
            y[col*M + slab*16 + lane] = 0.0f;
        }
        return;
    }
    if (m.filter && m.filter[e] != m.filter_val) {
        return;
    }
    __shared__ ai4k::mmvr_group group;
    moe_mixed_group(m, e, group);
    if (group.n == 0) {
        return;
    }
    // W: the resident expert stack (expert e at W + e*nb02) when there is no slot table (INKSPEC resident grouping)
    ai4k::mmvr_body<LAY, XSH, true, KT, 2, WARPS, 6, true, false, 1, 1, false, true, true>(m.table ? nullptr : W, Xq, Xs, y, M, M, 1,
            K, m, &group, bx);
}

// ---------------------------------------------------------------- turbo launchers (v2: Gemini's own launcher picks BN/WARPS/MINB)
template <int MODE, int XSH, bool ID, bool XPERM = false>
static void turbo_any(int bn, const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K,
                      const idmap & idm, int max_tiles, cudaStream_t st) {
    // the launcher picks BN from N: ID callers pass N = 0, so hand it the ids_helper tile width (the kernel takes the
    // per-tile column count from the idmap)
    if (ID) N = bn;
    if (bn != bn_of(N)) abort();
    ai4_turbo::launch_ampere_mmv_turbo<MODE, XSH, ID, false, 1, XPERM>(W, (const uint32_t *) q, nullptr, s, nullptr, Y, M, M, N, K, st,
                                                                     idm, max_tiles);
    CK(cudaGetLastError());
}
// gemm_s8_lowreg<64, 2, LAY, XSH, ID, 8, 2>: 256 threads, grid (ceil(M/16/8), ceil(N/64) | max_tiles), smem 2 stages
template <int LAY, int XSH, bool ID>
static void lowreg(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K,
                   const idmap & idm, int max_tiles, cudaStream_t st) {
    constexpr int smem = 2*ai4_turbo::gemm_lowreg_stage_bytes<64, LAY, 8>();
    static bool set = false;
    if (!set) { CK(cudaFuncSetAttribute(ai4_turbo::gemm_s8_lowreg<64, 2, LAY, XSH, ID, 8, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); set = true; }
    const dim3 grid((M/16 + 7)/8, ID ? max_tiles : (N + 63)/64);
    ai4_turbo::gemm_s8_lowreg<64, 2, LAY, XSH, ID, 8, 2><<<grid, 256, smem, st>>>(W, q, s, Y, M, M, N, K, idm);
    CK(cudaGetLastError());
}
// ---------------------------------------------------------------- ampere_mmv (as ai4_launch_ampere_mmv picks it)
template <int LAY, int XSH, bool ID>
static void ampere_any(int bn, const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K,
                       const idmap & idm, int max_tiles, cudaStream_t st) {
    if (g_sms >= 80 && bn == 8 && K >= 1024) {
        launch_ampere_mmv<8, LAY, XSH, ID, 8>(W, q, s, Y, M, M, N, K, st, idm, max_tiles);
        return;
    }
    switch (bn) {
        case 8:  launch_ampere_mmv<8,  LAY, XSH, ID, 4>(W, q, s, Y, M, M, N, K, st, idm, max_tiles); break;
        case 16: launch_ampere_mmv<16, LAY, XSH, ID, 4>(W, q, s, Y, M, M, N, K, st, idm, max_tiles); break;
        default: launch_ampere_mmv<32, LAY, XSH, ID, 4>(W, q, s, Y, M, M, N, K, st, idm, max_tiles); break;
    }
}
// ---------------------------------------------------------------- rc default dense
template <int LAY, int XSH>
static void rc_dense(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K, cudaStream_t st) {
    if (N <= 8) {
        launch_mmv<2, 6, true, LAY, XSH>(W, q, s, Y, M, M, N, K, st);
    } else if (N >= 512) {
        launch_gemm<128, 3, 4, LAY, XSH>(W, q, s, Y, M, M, N, K, st);
    } else {
        launch_gemm<64, 3, 4, LAY, XSH>(W, q, s, Y, M, M, N, K, st);
    }
}

// ---------------------------------------------------------------- data
static uint16_t f2h_bits(float f) { __half h = __float2half(f); uint16_t b; memcpy(&b, &h, 2); return b; }

// one weight matrix [M/16 slabs][K/128 units][32 B scales + CHB tiles], plain (non-v2) unit layouts only
static void fill_weights(std::vector<uint8_t> & w, int M, int K, int ub, std::mt19937 & rng) {
    const int64_t units = (int64_t) (M/16)*(K/128);
    w.resize((size_t) units*ub);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.5e-3f, 1.5e-3f);
    for (int64_t u = 0; u < units; ++u) {
        uint8_t * p = w.data() + u*ub;
        for (int r = 0; r < 16; ++r) { const uint16_t b = f2h_bits(sc(rng)); memcpy(p + 2*r, &b, 2); }
        for (int i = 32; i < ub; ++i) p[i] = (uint8_t) byte(rng);
    }
}

static void quantize(const float * X, int rows, int K, bool xperm, int8_t * q, float * s, cudaStream_t st) {
    if (K % 256 == 0) {
        if (xperm) rq4::launch_quantize_act<false, true>(X, K, q, s, K, rows, st);
        else       rq4::launch_quantize_act<false, false>(X, K, q, s, K, rows, st);
    } else {
        if (xperm) launch_quantize_act128<false, true>(X, K, q, s, K, rows, st);
        else       launch_quantize_act128<false, false>(X, K, q, s, K, rows, st);
    }
    CK(cudaGetLastError());
}

struct cmp { double max_abs, max_ref, rel; int64_t n_diff, n; bool bitwise; int64_t nan_a, nan_ref; };
static cmp compare(const std::vector<float> & a, const std::vector<float> & ref) {
    cmp c{0, 0, 0, 0, (int64_t) a.size(), true, 0, 0};
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i])) { c.nan_a++; c.bitwise = false; continue; }
        if (std::isnan(ref[i])) { c.nan_ref++; c.bitwise = false; continue; }
        const double d = std::fabs((double) a[i] - (double) ref[i]);
        c.max_abs = std::max(c.max_abs, d);
        c.max_ref = std::max(c.max_ref, (double) std::fabs(ref[i]));
        if (memcmp(&a[i], &ref[i], 4) != 0) { c.n_diff++; c.bitwise = false; }
    }
    c.rel = c.max_ref > 0 ? c.max_abs/c.max_ref : c.max_abs;
    return c;
}
static const char * verdict(const cmp & c) {
    if (c.nan_a || c.nan_ref) return "MISMATCH(NaN/unwritten)";
    if (c.bitwise) return "EXACT";
    if (std::isfinite(c.rel) && c.rel < 1e-5) return "ROUNDING";
    return "MISMATCH";
}

template <class F>
static double time_us(F && f, cudaStream_t st) {
    for (int i = 0; i < 10; ++i) f(i);
    CK(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, st));
    for (int i = 0; i < g_iters; ++i) f(i);
    CK(cudaEventRecord(e1, st));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaGetLastError());
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    return 1000.0*ms/g_iters;
}

struct arm { std::string name; std::function<void(int)> run; float * y; };

static void report(const char * kind, const char * shape, const char * lay, int M, int K, int N,
                   std::vector<arm> & arms, size_t ny, int ref_arm, cudaStream_t st) {
    // correctness: one call each on copy 0 / id set 0, vs arm ref_arm (the rc default)
    std::vector<std::vector<float>> out(arms.size(), std::vector<float>(ny));
    for (size_t a = 0; a < arms.size(); ++a) {
        CK(cudaMemsetAsync(arms[a].y, 0xFF, ny*4, st));   // NaN fill: unwritten outputs show as mismatches
        arms[a].run(-1);
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
        CK(cudaMemcpy(out[a].data(), arms[a].y, ny*4, cudaMemcpyDeviceToHost));
    }
    // speed: 5 interleaved rounds, median
    std::vector<std::vector<double>> us(arms.size());
    for (int r = 0; r < 5; ++r)
        for (size_t a = 0; a < arms.size(); ++a) us[a].push_back(time_us(arms[a].run, st));
    for (size_t a = 0; a < arms.size(); ++a) {
        std::sort(us[a].begin(), us[a].end());
        const double med = us[a][2];
        const cmp c = compare(out[a], out[ref_arm]);
        // also vs ampere_mmv (arm 1) when present: the turbo kernel keeps its sum order
        std::string vs_amp = "-";
        if (arms.size() > 1 && a >= 1 && arms[1].name.rfind("ampere", 0) == 0) {
            const cmp c1 = compare(out[a], out[1]);
            char b[96]; snprintf(b, sizeof b, "%s(%.1e)", verdict(c1), c1.rel); vs_amp = b;
        }
        printf("ROW %s %s %s M=%d K=%d N=%d %-15s us=%8.2f min=%8.2f vs_rc=%s rel=%.2e ndiff=%lld/%lld vs_ampere=%s\n",
               kind, shape, lay, M, K, N, arms[a].name.c_str(), med, us[a][0], verdict(c), c.rel,
               (long long) c.n_diff, (long long) c.n, vs_amp.c_str());
    }
    fflush(stdout);
}

// ---------------------------------------------------------------- dense case
template <int LAY>
static void dense_case(const char * shape, int M, int K, int N, cudaStream_t st, std::mt19937 & rng) {
    constexpr int UB = u_bytes<LAY>();
    const char * lay = LAY == LAY_AIT4_U ? "AIT4_U" : "AIT3_U";
    std::vector<uint8_t> hw; fill_weights(hw, M, K, UB, rng);
    const size_t wb = hw.size();
    const int copies = (int) std::max<size_t>(2, (96ull << 20)/wb + 1);
    uint8_t * W; CK(cudaMalloc(&W, wb*copies));
    for (int c = 0; c < copies; ++c) CK(cudaMemcpy(W + c*wb, hw.data(), wb, cudaMemcpyHostToDevice));
    std::vector<float> hx((size_t) N*K); std::normal_distribution<float> nd; for (auto & v : hx) v = nd(rng);
    float * X; CK(cudaMalloc(&X, hx.size()*4)); CK(cudaMemcpy(X, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
    const int xs = K % 256 == 0 ? 1 : 0;
    int8_t *q, *qp; float *s, *sp;
    CK(cudaMalloc(&q, (size_t) N*K)); CK(cudaMalloc(&qp, (size_t) N*K));
    CK(cudaMalloc(&s, (size_t) N*(K >> (7 + xs))*4)); CK(cudaMalloc(&sp, (size_t) N*(K >> (7 + xs))*4));
    quantize(X, N, K, false, q, s, st);
    quantize(X, N, K, true, qp, sp, st);
    const size_t ny = (size_t) M*N;
    std::vector<float *> ys(5); for (auto & y : ys) CK(cudaMalloc(&y, ny*4));
    const int bn = bn_of(N);
    auto wp = [=](int i) { return W + (size_t) (i < 0 ? 0 : i % copies)*wb; };
    std::vector<arm> arms;
    auto R = [&](auto xsh) {
        constexpr int XS = decltype(xsh)::value;
        arms.push_back({N <= 8 ? "rc-mmv" : "rc-gemm64", [=](int i) { rc_dense<LAY, XS>(wp(i), q, s, ys[0], M, N, K, st); }, ys[0]});
        arms.push_back({"ampere_mmv", [=](int i) { ampere_any<LAY, XS, false>(bn, wp(i), q, s, ys[1], M, N, K, idmap{}, 1, st); }, ys[1]});
        if constexpr (LAY == LAY_AIT4_U) {
            arms.push_back({"turbo4", [=](int i) { turbo_any<MODE_AIT4_S8, XS, false>(bn, wp(i), q, s, ys[2], M, N, K, idmap{}, 1, st); }, ys[2]});
        } else {
            arms.push_back({"turbo3w-dropin", [=](int i) { turbo_any<MODE_AIT3_S8_WROW, XS, false>(bn, wp(i), q, s, ys[2], M, N, K, idmap{}, 1, st); }, ys[2]});
            arms.push_back({"turbo3w-xperm", [=](int i) { turbo_any<MODE_AIT3_S8_WROW, XS, false, true>(bn, wp(i), qp, sp, ys[3], M, N, K, idmap{}, 1, st); }, ys[3]});
        }
    };
    if (xs) R(std::integral_constant<int, 1>{}); else R(std::integral_constant<int, 0>{});
    report("dense", shape, lay, M, K, N, arms, ny, 0, st);
    for (auto y : ys) CK(cudaFree(y));
    CK(cudaFree(W)); CK(cudaFree(X)); CK(cudaFree(q)); CK(cudaFree(qp)); CK(cudaFree(s)); CK(cudaFree(sp));
}

// ---------------------------------------------------------------- MUL_MAT_ID case (AIT4_U)
static void moe_case(const char * shape, int M, int K, int N, int ne11, cudaStream_t st, std::mt19937 & rng) {
    constexpr int LAY = LAY_AIT4_U;
    constexpr int UB = u_bytes<LAY>();
    const int n_expert = 128, n_used = 8;
    std::vector<uint8_t> h1; fill_weights(h1, M, K, UB, rng);
    const size_t nb02 = h1.size();
    uint8_t * W; CK(cudaMalloc(&W, nb02*n_expert));
    for (int e = 0; e < n_expert; ++e) {
        if (e) fill_weights(h1, M, K, UB, rng);
        CK(cudaMemcpy(W + e*nb02, h1.data(), nb02, cudaMemcpyHostToDevice));
    }
    const int n_rows = ne11*N;
    std::vector<float> hx((size_t) n_rows*K); std::normal_distribution<float> nd; for (auto & v : hx) v = nd(rng);
    float * X; CK(cudaMalloc(&X, hx.size()*4)); CK(cudaMemcpy(X, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
    const int xs = K % 256 == 0 ? 1 : 0;
    int8_t * q; float * s;
    CK(cudaMalloc(&q, (size_t) n_rows*K)); CK(cudaMalloc(&s, (size_t) n_rows*(K >> (7 + xs))*4));
    quantize(X, n_rows, K, false, q, s, st);
    // 4 id sets (top-8 distinct of 128 per token), rotated per call
    const int NSET = 4;
    const int64_t n_pairs = (int64_t) n_used*N;
    std::vector<int32_t> hid((size_t) NSET*n_pairs);
    for (int set = 0; set < NSET; ++set)
        for (int t = 0; t < N; ++t) {
            std::vector<int> perm(n_expert); for (int e = 0; e < n_expert; ++e) perm[e] = e;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int u = 0; u < n_used; ++u) hid[(size_t) set*n_pairs + t*n_used + u] = perm[u];
        }
    int32_t * ids; CK(cudaMalloc(&ids, hid.size()*4)); CK(cudaMemcpy(ids, hid.data(), hid.size()*4, cudaMemcpyHostToDevice));
    const size_t ny = (size_t) M*n_pairs;
    std::vector<float *> ys(4); for (auto & y : ys) CK(cudaMalloc(&y, ny*4));
    const int bn = bn_of(N);
    const int max_tiles = ids_max_tiles(n_expert, n_pairs, bn);
    int * routing[2];
    for (auto & r : routing) CK(cudaMalloc(&r, ids_helper_ints(n_expert, n_pairs, max_tiles)*4));
    auto idp = [=](int i) { return ids + (size_t) (i < 0 ? 0 : i % NSET)*n_pairs; };
    std::vector<arm> arms;
    auto R = [&](auto xsh) {
        constexpr int XS = decltype(xsh)::value;
        arms.push_back({N < 4 ? "rc-mmvr-direct" : "rc-grouped", [=](int i) {
            idmap m{};
            m.nb02 = nb02; m.direct_ids = (const char *) idp(i); m.direct_nb0 = 4; m.direct_nb1 = 4*n_used;
            m.direct_n_used = n_used; m.direct_ne11 = ne11; m.direct_n_expert = n_expert; m.direct_zero = true;
            if (N < 4) {   // ai4_spw_enabled (mode 2): n_tok >= 4; below: ai23_launch_mmvr<..,2,4,6,DIRECT> -> SINGLE_N (direct_zero)
                launch_mmvr<LAY, XS, true, 0, 2, 4, 6, true, false, 1, 1, true>(W, q, s, ys[0], M, M, N, K, st, m, (int) n_pairs);
                return;
            }
            constexpr int smem = 4*2*mmv_stage_bytes<true, LAY>();
            static bool set = false;
            if (!set) { CK(cudaFuncSetAttribute(ai4_table_grouped<LAY, XS, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); set = true; }
            const dim3 grid((M/16 + 3)/4, n_used, N);
            ai4_table_grouped<LAY, XS, 0><<<grid, 128, smem, st>>>(W, q, s, ys[0], M, K, m);
        }, ys[0]});
        arms.push_back({"ampere_mmv+ids", [=](int i) {
            const idmap m = launch_ids_helper(idp(i), 4, 4*n_used, n_used, N, ne11, n_expert, bn, max_tiles, nb02, routing[0], st);
            ampere_any<LAY, XS, true>(bn, W, q, s, ys[1], M, 0, K, m, max_tiles, st);
        }, ys[1]});
        arms.push_back({"turbo4+ids", [=](int i) {
            const idmap m = launch_ids_helper(idp(i), 4, 4*n_used, n_used, N, ne11, n_expert, bn, max_tiles, nb02, routing[1], st);
            turbo_any<MODE_AIT4_S8, XS, true>(bn, W, q, s, ys[2], M, 0, K, m, max_tiles, st);
        }, ys[2]});
        arms.push_back({"rc-mmvr-spw", [=](int i) {
            idmap m{};
            m.nb02 = nb02; m.direct_ids = (const char *) idp(i); m.direct_nb0 = 4; m.direct_nb1 = 4*n_used;
            m.direct_n_used = n_used; m.direct_ne11 = ne11; m.direct_n_expert = n_expert; m.direct_zero = true;
            launch_mmvr<LAY, XS, true, 0, 2, 4, 6, true, false, 1, 1, false, true>(W, q, s, ys[3], M, M, 1, K, st, m, (int) n_pairs);
        }, ys[3]});
    };
    if (xs) R(std::integral_constant<int, 1>{}); else R(std::integral_constant<int, 0>{});
    report("moe", shape, "AIT4_U", M, K, N, arms, ny, 0, st);
    // routing helper alone, for reference
    const double ids_us = time_us([&](int i) {
        launch_ids_helper(idp(i), 4, 4*n_used, n_used, N, ne11, n_expert, bn, max_tiles, nb02, routing[0], st); }, st);
    printf("ROW moe %s AIT4_U M=%d K=%d N=%d %-15s us=%8.2f\n", shape, M, K, N, "ids_helper-only", ids_us);
    for (auto y : ys) CK(cudaFree(y));
    for (auto r : routing) CK(cudaFree(r));
    CK(cudaFree(W)); CK(cudaFree(X)); CK(cudaFree(q)); CK(cudaFree(s)); CK(cudaFree(ids));
}

// ---------------------------------------------------------------- dense GEMM / prefill case (AIT4_U), N >= 64
static void gemm_case(const char * shape, int M, int K, int N, cudaStream_t st, std::mt19937 & rng) {
    constexpr int LAY = LAY_AIT4_U;
    constexpr int UB = u_bytes<LAY>();
    std::vector<uint8_t> hw; fill_weights(hw, M, K, UB, rng);
    const size_t wb = hw.size();
    uint8_t * W; CK(cudaMalloc(&W, wb)); CK(cudaMemcpy(W, hw.data(), wb, cudaMemcpyHostToDevice));
    std::vector<float> hx((size_t) N*K); std::normal_distribution<float> nd; for (auto & v : hx) v = nd(rng);
    float * X; CK(cudaMalloc(&X, hx.size()*4)); CK(cudaMemcpy(X, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
    const int xs = K % 256 == 0 ? 1 : 0;
    int8_t * q; float * s;
    CK(cudaMalloc(&q, (size_t) N*K)); CK(cudaMalloc(&s, (size_t) N*(K >> (7 + xs))*4));
    quantize(X, N, K, false, q, s, st);
    int8_t * dec; CK(cudaMalloc(&dec, (size_t) M*K));   // decoded scratch (full layer: covers prefill_v2 and any strip)
    const size_t ny = (size_t) M*N;
    std::vector<float *> ys(4); for (auto & y : ys) CK(cudaMalloc(&y, ny*4));
    std::vector<arm> arms;
    auto R = [&](auto xsh) {
        constexpr int XS = decltype(xsh)::value;
        arms.push_back({N >= 512 ? "rc-gemm128" : "rc-gemm64", [=](int) { rc_dense<LAY, XS>(W, q, s, ys[0], M, N, K, st); }, ys[0]});
        if (N >= 512) {
            arms.push_back({"prefill_v2(off)", [=](int) { launch_prefill_v2<LAY, XS>(W, q, s, dec, ys[2], M, M, N, K, st); CK(cudaGetLastError()); }, ys[2]});
        }
        arms.push_back({"lowreg2(forced)", [=](int) { lowreg<LAY, XS, false>(W, q, s, ys[3], M, N, K, idmap{}, 1, st); }, ys[3]});
        arms.push_back({"lowreg-v3auto", [=](int) { ai4_turbo::launch_gemm_s8_lowreg<LAY, XS, false>(W, q, s, ys[1], M, M, N, K, st, idmap{}, 1, g_sms); CK(cudaGetLastError()); }, ys[1]});
    };
    if (xs) R(std::integral_constant<int, 1>{}); else R(std::integral_constant<int, 0>{});
    const int it = g_iters; g_iters = std::max(10, g_iters/(N >= 512 ? 8 : 2));
    report("gemm", shape, "AIT4_U", M, K, N, arms, ny, 0, st);
    g_iters = it;
    for (auto y : ys) CK(cudaFree(y));
    CK(cudaFree(W)); CK(cudaFree(X)); CK(cudaFree(q)); CK(cudaFree(s)); CK(cudaFree(dec));
}

// ---------------------------------------------------------------- MUL_MAT_ID GEMM / prefill case (AIT4_U), N >= 64 tokens
static void moe_gemm_case(const char * shape, int M, int K, int N, int ne11, cudaStream_t st, std::mt19937 & rng) {
    constexpr int LAY = LAY_AIT4_U;
    constexpr int UB = u_bytes<LAY>();
    const int n_expert = 128, n_used = 8;
    std::vector<uint8_t> h1; fill_weights(h1, M, K, UB, rng);
    const size_t nb02 = h1.size();
    uint8_t * W; CK(cudaMalloc(&W, nb02*n_expert));
    for (int e = 0; e < n_expert; ++e) {
        if (e) fill_weights(h1, M, K, UB, rng);
        CK(cudaMemcpy(W + e*nb02, h1.data(), nb02, cudaMemcpyHostToDevice));
    }
    const int n_rows = ne11*N;
    std::vector<float> hx((size_t) n_rows*K); std::normal_distribution<float> nd; for (auto & v : hx) v = nd(rng);
    float * X; CK(cudaMalloc(&X, hx.size()*4)); CK(cudaMemcpy(X, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
    const int xs = K % 256 == 0 ? 1 : 0;
    int8_t * q; float * s;
    CK(cudaMalloc(&q, (size_t) n_rows*K)); CK(cudaMalloc(&s, (size_t) n_rows*(K >> (7 + xs))*4));
    quantize(X, n_rows, K, false, q, s, st);
    const int64_t n_pairs = (int64_t) n_used*N;
    std::vector<int32_t> hid((size_t) n_pairs);
    for (int t = 0; t < N; ++t) {
        std::vector<int> perm(n_expert); for (int e = 0; e < n_expert; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int u = 0; u < n_used; ++u) hid[(size_t) t*n_used + u] = perm[u];
    }
    int32_t * ids; CK(cudaMalloc(&ids, hid.size()*4)); CK(cudaMemcpy(ids, hid.data(), hid.size()*4, cudaMemcpyHostToDevice));
    const size_t ny = (size_t) M*n_pairs;
    std::vector<float *> ys(2); for (auto & y : ys) CK(cudaMalloc(&y, ny*4));
    const int bn_rc = N >= 512 ? 128 : 64;   // rc rate-4 ID tile (bn128 at n_tok >= GGML_CUDA_AI4_BN128_MIN = 512)
    const int mt_rc = ids_max_tiles(n_expert, n_pairs, bn_rc), mt_lr = ids_max_tiles(n_expert, n_pairs, 64);
    int * routing[2];
    CK(cudaMalloc(&routing[0], ids_helper_ints(n_expert, n_pairs, mt_rc)*4));
    CK(cudaMalloc(&routing[1], ids_helper_ints(n_expert, n_pairs, mt_lr)*4));
    std::vector<arm> arms;
    auto R = [&](auto xsh) {
        constexpr int XS = decltype(xsh)::value;
        arms.push_back({N >= 512 ? "rc-idgemm128+ids" : "rc-idgemm64+ids", [=](int) {
            const idmap m = launch_ids_helper(ids, 4, 4*n_used, n_used, N, ne11, n_expert, bn_rc, mt_rc, nb02, routing[0], st);
            if (bn_rc == 128) launch_gemm<128, 3, 4, LAY, XS, true>(W, q, s, ys[0], M, M, 0, K, st, m, mt_rc);
            else              launch_gemm<64,  3, 4, LAY, XS, true>(W, q, s, ys[0], M, M, 0, K, st, m, mt_rc);
        }, ys[0]});
        arms.push_back({"lowreg-id+ids", [=](int) {
            const idmap m = launch_ids_helper(ids, 4, 4*n_used, n_used, N, ne11, n_expert, 64, mt_lr, nb02, routing[1], st);
            lowreg<LAY, XS, true>(W, q, s, ys[1], M, 0, K, m, mt_lr, st);
        }, ys[1]});
    };
    if (xs) R(std::integral_constant<int, 1>{}); else R(std::integral_constant<int, 0>{});
    const int it = g_iters; g_iters = std::max(10, g_iters/(N >= 512 ? 8 : 2));
    report("moegemm", shape, "AIT4_U", M, K, N, arms, ny, 0, st);
    g_iters = it;
    for (auto y : ys) CK(cudaFree(y));
    for (auto r : routing) CK(cudaFree(r));
    CK(cudaFree(W)); CK(cudaFree(X)); CK(cudaFree(q)); CK(cudaFree(s)); CK(cudaFree(ids));
}

// ---------------------------------------------------------------- section 'e': v3 >48 KB dynamic-SMEM launch smoke (launch + sync, no NaN check)
static void smem48_smoke(cudaStream_t st, std::mt19937 & rng) {
    const int M = 2304, K = 2304, NMAX = 512;
    std::vector<uint8_t> hb((size_t) M*K); for (auto & b : hb) b = (uint8_t) rng();
    uint8_t * W, * lut; uint32_t * xh, * xl; float * xs, * Y; uint4 * dec;
    CK(cudaMalloc(&W, hb.size())); CK(cudaMemcpy(W, hb.data(), hb.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&lut, 65536)); CK(cudaMemcpy(lut, hb.data(), 65536, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&xh, (size_t) NMAX*K)); CK(cudaMemcpy(xh, hb.data(), (size_t) NMAX*K, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&xl, (size_t) NMAX*K)); CK(cudaMemcpy(xl, hb.data() + 7, (size_t) NMAX*K, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&xs, (size_t) NMAX*K)); CK(cudaMemset(xs, 0, (size_t) NMAX*K));
    CK(cudaMalloc(&Y, (size_t) M*NMAX*4)); CK(cudaMalloc(&dec, (size_t) M*K));
    auto run = [&](const char * nm, auto f) {
        f(); cudaError_t e1 = cudaGetLastError(); cudaError_t e2 = cudaStreamSynchronize(st);
        printf("smem48 %-44s launch=%s sync=%s\n", nm, cudaGetErrorString(e1), cudaGetErrorString(e2));
        if (e1 != cudaSuccess || e2 != cudaSuccess) exit(5);
    };
    using namespace ai4_turbo;
    printf("smem48 sizes: mmv PAIR_LUT_S4 LUT16 BN8/16/32/64 = %d/%d/%d/%d B, lowreg S3 = %d B, predec_s4 BN256 = %d B, BN128 A8 = %d B\n",
        turbo_mmv_smem_bytes<8, MODE_PAIR_LUT_S4, 4, 2, 16>(), turbo_mmv_smem_bytes<16, MODE_PAIR_LUT_S4, 4, 2, 16>(),
        turbo_mmv_smem_bytes<32, MODE_PAIR_LUT_S4, 4, 2, 16>(), turbo_mmv_smem_bytes<64, MODE_PAIR_LUT_S4, 8, 2, 16>(),
        3*gemm_lowreg_stage_bytes<64, LAY_AIT4_U, 8>(), 2*gemm_s4_stage_bytes<256, 2, 8, false>(), 2*gemm_s4_stage_bytes<128, 2, 8, true>());
    for (int n : {8, 16, 32, 64}) {
        char b[64]; snprintf(b, sizeof b, "mmv_turbo PAIR_LUT_S4 LUT16 N=%d", n);
        run(b, [&] { launch_ampere_mmv_turbo<MODE_PAIR_LUT_S4, 1, false, false, 16, false>(W, xh, xl, xs, lut, Y, M, M, n, K, st); });
    }
    run("prefill_l2_tiled_s4 A4 (predec BN256) N=512", [&] { launch_prefill_l2_tiled_s4<MODE_PAIR_LUT_S4, false, 1, 544>(W, lut, dec, xh, xl, xs, Y, M, M, NMAX, K, st); });
    run("prefill_l2_tiled_s4 A8_SPLIT (BN128) N=512", [&] { launch_prefill_l2_tiled_s4<MODE_PAIR_LUT_S4, true, 1, 544>(W, lut, dec, xh, xl, xs, Y, M, M, NMAX, K, st); });
    CK(cudaFree(W)); CK(cudaFree(lut)); CK(cudaFree(xh)); CK(cudaFree(xl)); CK(cudaFree(xs)); CK(cudaFree(Y)); CK(cudaFree(dec));
}

int main(int argc, char ** argv) {
    if (argc > 1) g_iters = atoi(argv[1]);
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    g_sms = p.multiProcessorCount;
    printf("device %s sms=%d cc=%d.%d iters=%d\n", p.name, g_sms, p.major, p.minor, g_iters);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    std::mt19937 rng(1234);
    const char * sec = argc > 2 ? argv[2] : "abcd";
    const int Ns[] = {1, 4, 5, 10, 20, 32};
    std::vector<int> Nm = {1, 4, 5, 10, 20, 32};   // AIPB_NM=1,4,5,8,16 overrides the MoE widths
    if (const char * e = getenv("AIPB_NM")) { Nm.clear(); for (const char * c = e; *c;) { Nm.push_back(atoi(c)); while (*c && *c != ',') ++c; if (*c) ++c; } }
    struct shp { const char * name; int M, K; } dense[] = {
        {"gate_up", 2304, 2304}, {"down", 2304, 1152}, {"attn_q", 3072, 2304}, {"dense5120", 5120, 5120} };
    if (strchr(sec, 'a') || strchr(sec, 'b'))
        for (const auto & d : dense)
            for (int N : Ns) {
                if (strchr(sec, 'a')) dense_case<LAY_AIT4_U>(d.name, d.M, d.K, N, st, rng);
                if (strchr(sec, 'b')) dense_case<LAY_AIT3_U>(d.name, d.M, d.K, N, st, rng);
            }
    if (strchr(sec, 'a'))
        for (int N : Nm) {
            moe_case("exp_gate_up", 2304, 2304, N, 1, st, rng);
            moe_case("exp_down", 2304, 1152, N, 8, st, rng);
        }
    struct shp gd[] = { {"gate_up", 2304, 2304}, {"down", 2304, 1152}, {"attn_q", 3072, 2304}, {"dense5120", 5120, 5120},
                        {"ffn17408", 17408, 5120} };
    for (int N : {64, 128, 256, 384, 512, 2048}) {
        const bool big = N >= 512;
        if (!strchr(sec, big ? 'c' : 'd')) continue;
        for (const auto & d : gd) gemm_case(d.name, d.M, d.K, N, st, rng);
        moe_gemm_case("exp_gate_up", 2304, 2304, N, 1, st, rng);
        moe_gemm_case("exp_down", 2304, 1152, N, 8, st, rng);
    }
    if (strchr(sec, 'e')) smem48_smoke(st, rng);
    printf("DONE\n");
    return 0;
}
