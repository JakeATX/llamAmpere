// Standalone CPU & PTX-emulation verification test for Ampere Wave-1 lossless optimizations
// (ampere-opt.cuh: GGML_CUDA_AMP_EVICT_FIRST, GGML_CUDA_AMP_L2_SWIZZLE, GGML_CUDA_AMP_QPTX).

#include "ampere-opt.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define CHECK(cond, msg, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n",                       \
                         __FILE__, __LINE__, ##__VA_ARGS__);                      \
            return 1;                                                             \
        }                                                                         \
    } while (0)

static uint32_t xorshift32(uint32_t & s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static int32_t scalar_rn_to_i32_sim(float x) {
    // Models sm_86 __float2int_rn (cvt.rni.s32.f32): NaN->0, saturate to [INT32_MIN, INT32_MAX],
    // round-to-nearest-even for finite values.
    if (std::isnan(x)) {
        return 0;
    }
    if (x >= 2147483648.0f) {
        return INT32_MAX;
    }
    if (x <= -2147483648.0f) {
        return INT32_MIN;
    }
    const float r = std::nearbyint(x); // IEEE default FE_TONEAREST (ties-to-even)
    if (r >= 2147483648.0f) return INT32_MAX;
    if (r <= -2147483648.0f) return INT32_MIN;
    return static_cast<int32_t>(r);
}

static uint32_t scalar_pack_s8x4_clamp127(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    auto cl = [](int32_t q) -> uint8_t {
        if (q < -127) q = -127;
        if (q >  127) q =  127;
        return static_cast<uint8_t>(static_cast<int8_t>(q));
    };
    return static_cast<uint32_t>(cl(q0))
         | (static_cast<uint32_t>(cl(q1)) <<  8)
         | (static_cast<uint32_t>(cl(q2)) << 16)
         | (static_cast<uint32_t>(cl(q3)) << 24);
}

static int test_flags_default_and_parsing() {
    // Verify default-OFF state when env vars are unset (do not set them in test env).
    if (std::getenv("GGML_CUDA_AMP_EVICT_FIRST") == nullptr) {
        CHECK(ggml_cuda_amp_evict_first_mode() == 0, "default EVICT_FIRST mode must be 0");
        CHECK(!ggml_cuda_amp_evict_first_on(), "default EVICT_FIRST must be off");
    }
    if (std::getenv("GGML_CUDA_AMP_L2_SWIZZLE") == nullptr) {
        CHECK(!ggml_cuda_amp_l2_swizzle_on(), "default L2_SWIZZLE must be off");
    }
    if (std::getenv("GGML_CUDA_AMP_QPTX") == nullptr) {
        CHECK(!ggml_cuda_amp_qptx_on(), "default QPTX must be off");
    }

    CHECK(amp_parse_flag_str(nullptr, 1) == 0, "nullptr -> 0");
    CHECK(amp_parse_flag_str("",      1) == 0, "empty -> 0");
    CHECK(amp_parse_flag_str("0",     1) == 0, "0 -> 0");
    CHECK(amp_parse_flag_str("1",     1) == 1, "1 -> 1");
    CHECK(amp_parse_flag_str("2",     1) <  0, "2 invalid for max=1");
    CHECK(amp_parse_flag_str("2",     2) == 2, "2 valid for max=2");
    CHECK(amp_parse_flag_str("3",     2) <  0, "3 invalid for max=2");
    CHECK(amp_parse_flag_str("-1",    2) <  0, "-1 invalid");
    CHECK(amp_parse_flag_str("10",    2) <  0, "10 invalid");
    CHECK(amp_parse_flag_str("true",  2) <  0, "true invalid");
    CHECK(amp_parse_flag_str(" 1",    2) <  0, "leading space invalid");
    CHECK(amp_parse_flag_str("1x",    2) <  0, "trailing junk invalid");
    return 0;
}

static int verify_swizzle_bijection(int grid_m, int grid_n, int group_m) {
    const size_t total = static_cast<size_t>(grid_m) * static_cast<size_t>(grid_n);
    std::vector<uint8_t> seen(total, 0);

    for (int by = 0; by < grid_n; ++by) {
        for (int bx = 0; bx < grid_m; ++bx) {
            int mt = -1, nt = -1;
            amp_l2_swizzle_2d(bx, by, grid_m, grid_n, group_m, mt, nt);
            CHECK(mt >= 0 && mt < grid_m && nt >= 0 && nt < grid_n,
                  "out of bounds (%d,%d) for grid=(%d,%d) G=%d at bx=%d by=%d",
                  mt, nt, grid_m, grid_n, group_m, bx, by);
            if (group_m <= 0 || group_m >= grid_m || grid_n <= 1) {
                CHECK(mt == bx && nt == by,
                      "identity failed for grid=(%d,%d) G=%d: got (%d,%d) expected (%d,%d)",
                      grid_m, grid_n, group_m, mt, nt, bx, by);
            }
            const size_t idx = static_cast<size_t>(nt) * static_cast<size_t>(grid_m) + static_cast<size_t>(mt);
            CHECK(seen[idx] == 0, "duplicate tile (%d,%d) for grid=(%d,%d) G=%d", mt, nt, grid_m, grid_n, group_m);
            seen[idx] = 1;
        }
    }
    for (size_t i = 0; i < total; ++i) {
        CHECK(seen[i] == 1, "missing tile at linear %zu for grid=(%d,%d) G=%d", i, grid_m, grid_n, group_m);
    }
    return 0;
}

static int test_l2_swizzle() {
    // 1. Exhaustive bijection across edge, prime, non-multiple, and real LLM grids.
    const int gm_list[] = { 1, 2, 3, 5, 7, 8, 13, 16, 29, 64, 100, 136, 137 };
    const int gn_list[] = { 1, 2, 3, 4, 7, 8, 13, 16, 19, 31 };
    const int grp_list[] = { -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 64, 136, 200 };

    for (int gm : gm_list) {
        for (int gn : gn_list) {
            for (int g : grp_list) {
                if (verify_swizzle_bijection(gm, gn, g) != 0) {
                    return 1;
                }
            }
        }
    }

    // 2. Analytical group_m checks calibrated for Ampere 6 MB L2 / 82 SMs.
    CHECK(amp_l2_swizzle_group_m(1, 16, 84000, 524288) == 0, "grid_m=1 must be no-op");
    CHECK(amp_l2_swizzle_group_m(64, 1, 84000, 524288) == 0, "grid_n=1 must be no-op");
    CHECK(amp_l2_swizzle_group_m(50000, 50000, 84000, 524288) == 0, "32-bit overflow guard must return 0");

    // AIF25_V3 BM=64 BN=128 K=4096 M=4096 N=2048 -> grid=(64,16), w_tile=84KB, x_tile=512KB
    const int g_aif25 = amp_l2_swizzle_group_m(64, 16, 84480, 524288, 82, 6LL * 1024 * 1024);
    CHECK(g_aif25 >= 2 && g_aif25 <= 16 && g_aif25 < 64, "AIF25_V3 group_m out of range: %d", g_aif25);
    CHECK(verify_swizzle_bijection(64, 16, g_aif25) == 0, "AIF25_V3 bijection failed");

    // AI65NL BM=128 BN=128 K=5120 M=17408 N=2048 -> grid=(136,16), w_tile=542720B, x_tile=655360B
    const int g_ai65 = amp_l2_swizzle_group_m(136, 16, 542720, 655360, 82, 6LL * 1024 * 1024);
    CHECK(g_ai65 >= 2 && g_ai65 <= 6, "AI65NL BM=128 group_m must respect 6 MB L2 budget: got %d", g_ai65);
    CHECK((int64_t) g_ai65 * 542720LL <= 3600000LL, "AI65NL strip weight footprint too large for 6 MB L2");
    CHECK(verify_swizzle_bijection(136, 16, g_ai65) == 0, "AI65NL bijection failed");

    // Verify temporal locality improvement: CTA (0,0) and its weight-sharing partner (m=0,n=1)
    // must launch only g_ai65 CTAs apart instead of grid_m=136 CTAs apart!
    int mt0, nt0, mt1, nt1;
    amp_l2_swizzle_2d(0, 0, 136, 16, g_ai65, mt0, nt0);
    amp_l2_swizzle_2d(g_ai65, 0, 136, 16, g_ai65, mt1, nt1);
    CHECK(mt0 == 0 && nt0 == 0 && mt1 == 0 && nt1 == 1,
          "expected (0,0)->(0,0) and (%d,0)->(0,1), got (%d,%d) and (%d,%d)",
          g_ai65, mt0, nt0, mt1, nt1);

    // AI4-prefill-v2 BM=128 BN=256 K=4096 M=8192 N=2048 -> grid=(64,8), w_tile=512KB, x_tile=1MB
    const int g_ai4 = amp_l2_swizzle_group_m(64, 8, 524288, 1048576, 82, 6LL * 1024 * 1024);
    CHECK(g_ai4 >= 2 && g_ai4 <= 8 && g_ai4 < 64, "AI4-pv2 group_m out of range: %d", g_ai4);
    CHECK(verify_swizzle_bijection(64, 8, g_ai4) == 0, "AI4-pv2 bijection failed");
    return 0;
}

static int test_qptx_clamp_and_pack() {
    // 1. Exhaustive per-byte check of amp_clamp_s8x4_neg127 across all 256 values x 4 lanes.
    for (int lane = 0; lane < 4; ++lane) {
        for (int b = 0; b < 256; ++b) {
            // Fill neighbor lanes with tricky carry boundaries (0x7F, 0x80, 0xFF).
            const uint32_t bg = 0x7F80FF7Fu & ~(0xFFu << (lane * 8));
            const uint32_t in = bg | (static_cast<uint32_t>(b) << (lane * 8));
            const uint32_t got = amp_clamp_s8x4_neg127(in);
            for (int k = 0; k < 4; ++k) {
                const uint8_t ib = static_cast<uint8_t>((in >> (k * 8)) & 0xFFu);
                const uint8_t eb = (ib == 0x80u) ? 0x81u : ib;
                const uint8_t gb = static_cast<uint8_t>((got >> (k * 8)) & 0xFFu);
                CHECK(gb == eb, "clamp_s8x4_neg127 mismatch in=0x%08x lane=%d got=0x%02x exp=0x%02x",
                      in, k, gb, eb);
            }
        }
    }

    // 2. Boundary int32 values for cvt.pack.sat.s8.s32.b32 + -128->-127 clamp + dp4a sum.
    const int32_t edges[] = {
        INT32_MIN, -100000, -129, -128, -127, -126, -2, -1, 0, 1, 2, 126, 127, 128, 129, 100000, INT32_MAX
    };
    constexpr int NE = static_cast<int>(sizeof(edges) / sizeof(edges[0]));
    for (int i0 = 0; i0 < NE; ++i0) {
        for (int i1 = 0; i1 < NE; ++i1) {
            for (int i2 = 0; i2 < NE; ++i2) {
                const int32_t q0 = edges[i0];
                const int32_t q1 = edges[i1];
                const int32_t q2 = edges[i2];
                const int32_t q3 = edges[(i0 + i1 + i2) % NE];
                const uint32_t got = amp_host_pack_s8x4_clamp127(q0, q1, q2, q3);
                const uint32_t ref = scalar_pack_s8x4_clamp127(q0, q1, q2, q3);
                CHECK(got == ref, "pack mismatch (%d,%d,%d,%d): got=0x%08x ref=0x%08x",
                      q0, q1, q2, q3, got, ref);
                const int32_t c0 = std::max(-127, std::min(127, q0));
                const int32_t c1 = std::max(-127, std::min(127, q1));
                const int32_t c2 = std::max(-127, std::min(127, q2));
                const int32_t c3 = std::max(-127, std::min(127, q3));
                CHECK(amp_host_dp4a_sum_s8x4(got) == (c0 + c1 + c2 + c3),
                      "dp4a sum mismatch for (%d,%d,%d,%d)", q0, q1, q2, q3);
            }
        }
    }

    // 3. End-to-end float quantization including ties-to-even, subnormal amax overflow, +-0, +-Inf.
    uint32_t rng = 0x12345678u;
    const float special_scales[] = { 0.0f, 1e-40f, 1e-38f, 1e-10f, 1.0f, 127.0f, 1e20f, 1e38f };
    for (float scale : special_scales) {
        for (int iter = 0; iter < 5000; ++iter) {
            float v[4];
            if (iter == 0) {
                v[0] = -scale; v[1] = scale; v[2] = -0.0f; v[3] = 0.0f;
            } else if (iter == 1) {
                v[0] = -std::numeric_limits<float>::infinity();
                v[1] =  std::numeric_limits<float>::infinity();
                v[2] =  std::numeric_limits<float>::quiet_NaN();
                v[3] =  0.5f * scale;
            } else {
                for (int k = 0; k < 4; ++k) {
                    const int32_t r = static_cast<int32_t>(xorshift32(rng) % 513u) - 256;
                    v[k] = (static_cast<float>(r) * 0.5f) * (scale / 127.0f);
                }
            }
            const float amax = std::fmax(std::fmax(std::fabs(v[0]), std::fabs(v[1])),
                                         std::fmax(std::fabs(v[2]), std::fabs(v[3])));
            const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t q0 = scalar_rn_to_i32_sim(v[0] * inv_s);
            const int32_t q1 = scalar_rn_to_i32_sim(v[1] * inv_s);
            const int32_t q2 = scalar_rn_to_i32_sim(v[2] * inv_s);
            const int32_t q3 = scalar_rn_to_i32_sim(v[3] * inv_s);
            const uint32_t got = amp_host_pack_s8x4_clamp127(q0, q1, q2, q3);
            const uint32_t ref = scalar_pack_s8x4_clamp127(q0, q1, q2, q3);
            CHECK(got == ref, "float quant pack mismatch scale=%g iter=%d got=0x%08x ref=0x%08x",
                  scale, iter, got, ref);
        }
    }
    return 0;
}

// Matches CUDA PTX max.f32 / fmaxf: if either operand is NaN (qNaN or sNaN), return the other.
// (glibc std::fmax on x86-64 quiets sNaN to qNaN instead of returning the finite operand.)
static inline float cuda_fmaxf_ref(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return std::fmax(a, b);
}

static int test_qptx_redux_max_and_fwht() {
    uint32_t rng = 0xCAFEBABEu;

    // 1. Verify REDUX.SYNC.MAX.U32 (with NaN lane masking) bit-exactness vs 5-step butterfly fmaxf
    //    across 10,000 warps including mixed qNaN/sNaN + finite/zero/Inf, all-NaN, and subnormal cases.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float snan = amp_host_u32_to_float(0x7F833D92u);
    const float pinf = std::numeric_limits<float>::infinity();
    for (int w = 0; w < 10000; ++w) {
        float vals[32];
        if (w == 0) {
            for (int i = 0; i < 32; ++i) vals[i] = (i & 1) ? -0.0f : 0.0f;
        } else if (w == 1) {
            for (int i = 0; i < 32; ++i) vals[i] = (i == 17) ? -1e-45f : 0.0f; // subnormal
        } else if (w == 2) {
            for (int i = 0; i < 32; ++i) vals[i] = (i == 31) ? -pinf : 42.0f;
        } else if (w == 3) {
            // Regression for Finding 1: 1 qNaN lane mixed with 1.0f must return 1.0f (not NaN)
            for (int i = 0; i < 32; ++i) vals[i] = (i == 7) ? qnan : 1.0f;
        } else if (w == 4) {
            // 31 NaN lanes + 1 +0.0f lane -> must return +0.0f
            for (int i = 0; i < 32; ++i) vals[i] = (i == 23) ? 0.0f : qnan;
        } else if (w == 5) {
            // 31 NaN lanes + 1 +Inf lane -> must return +Inf
            for (int i = 0; i < 32; ++i) vals[i] = (i == 0) ? pinf : qnan;
        } else if (w == 6) {
            // 31 NaN lanes + 1 subnormal lane -> must return subnormal
            for (int i = 0; i < 32; ++i) vals[i] = (i == 31) ? 1e-45f : qnan;
        } else if (w == 7) {
            // All 32 lanes NaN -> must return NaN
            for (int i = 0; i < 32; ++i) vals[i] = qnan;
        } else if (w == 8) {
            // 1 sNaN lane mixed with 1.0f -> must return 1.0f
            for (int i = 0; i < 32; ++i) vals[i] = (i == 31) ? snan : 1.0f;
        } else {
            for (int i = 0; i < 32; ++i) {
                const uint32_t u = xorshift32(rng);
                // Keep full float bit patterns including NaNs (~1/16 injected NaNs to stress mixed warps)
                vals[i] = ((u & 0xFu) == 0u && (w & 3) == 0) ? qnan : amp_host_u32_to_float(u);
            }
        }
        // Apply fabsf at the call site, matching the actual CUDA kernels.
        float abs_vals[32];
        float ref[32];
        for (int i = 0; i < 32; ++i) {
            abs_vals[i] = std::fabs(vals[i]);
            ref[i]      = abs_vals[i];
        }
        for (int o = 16; o > 0; o >>= 1) {
            float nxt[32];
            for (int i = 0; i < 32; ++i) nxt[i] = cuda_fmaxf_ref(ref[i], ref[i ^ o]);
            std::memcpy(ref, nxt, sizeof(ref));
        }
        const float got = amp_host_redux_max_nonneg_f32(abs_vals);
        if (std::isnan(ref[0])) {
            CHECK(std::isnan(got), "redux_max expected NaN for all-NaN warp=%d got=0x%08x",
                  w, amp_host_float_to_u32(got));
        } else {
            CHECK(amp_host_float_to_u32(got) == amp_host_float_to_u32(ref[0]),
                  "redux_max mismatch warp=%d got=0x%08x ref=0x%08x",
                  w, amp_host_float_to_u32(got), amp_host_float_to_u32(ref[0]));
        }
    }

    // 2. Verify branchless FMA FWHT butterfly bit-exactness (incl. all 4 signed-zero combos!).
    const float sz[2] = { 0.0f, -0.0f };
    for (float v : sz) {
        for (float o : sz) {
            for (int hi = 0; hi < 2; ++hi) {
                const float ref = hi ? (o - v) : (o + v);
                const float got = amp_fwht_butterfly_fma(v, o, hi ? -1.0f : 1.0f);
                CHECK(amp_host_float_to_u32(got) == amp_host_float_to_u32(ref),
                      "signed-zero fwht mismatch hi=%d got=0x%08x ref=0x%08x",
                      hi, amp_host_float_to_u32(got), amp_host_float_to_u32(ref));
            }
        }
    }
    for (int i = 0; i < 100000; ++i) {
        uint32_t ua = xorshift32(rng), ub = xorshift32(rng);
        if (((ua >> 23) & 0xFFu) == 0xFFu) ua &= 0xFF800000u;
        if (((ub >> 23) & 0xFFu) == 0xFFu) ub &= 0xFF800000u;
        const float v = amp_host_u32_to_float(ua);
        const float o = amp_host_u32_to_float(ub);
        for (int hi = 0; hi < 2; ++hi) {
            const float ref = hi ? (o - v) : (o + v);
            const float got = amp_fwht_butterfly_fma(v, o, hi ? -1.0f : 1.0f);
            if (std::isnan(ref)) {
                CHECK(std::isnan(got), "expected NaN for Inf-Inf at i=%d", i);
            } else {
                CHECK(amp_host_float_to_u32(got) == amp_host_float_to_u32(ref),
                      "fwht mismatch i=%d hi=%d got=0x%08x ref=0x%08x",
                      i, hi, amp_host_float_to_u32(got), amp_host_float_to_u32(ref));
            }
        }
    }
    return 0;
}

int main() {
    if (test_flags_default_and_parsing() != 0) return 1;
    if (test_l2_swizzle() != 0)                return 1;
    if (test_qptx_clamp_and_pack() != 0)       return 1;
    if (test_qptx_redux_max_and_fwht() != 0)   return 1;
    std::printf("PASS: test-ampere-l2-opt-cpu (flags, 2D L2 swizzle bijection, bit-exact QPTX)\n");
    return 0;
}
