// Pure-CPU verification harness for LLAMA_NANO_MMID2 routed-expert MUL_MAT_ID kernels
// (MXFP4, AIF25_V3, AIF25_V3_128 at N=1..8).
// Zero CUDA runtime dependency and GGML_BACKEND_DL-safe (uses only ggml-base + dynamic CPU backend).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-aif25v3.h"
#include "nano-mmid2-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static uint64_t g_rng_state = 0x20261219CAFEBABEULL;

static uint64_t next_u64() {
    g_rng_state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = g_rng_state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float next_f32(float lo = -1.0f, float hi = 1.0f) {
    const double u = (double) (next_u64() >> 11) * (1.0 / (double) (1ULL << 53));
    return (float) (lo + (hi - lo) * u);
}

static int g_checks = 0;

#define CHECK(cond, ...) \
    do { \
        ++g_checks; \
        if (!(cond)) { \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__); \
            fprintf(stderr, "\n"); \
            return 1; \
        } \
    } while (0)

static bool bit_eq(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

static double calc_nmse(const float * a, const float * b, size_t n) {
    double sum_err = 0.0;
    double sum_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        sum_err += d * d;
        sum_ref += (double) b[i] * (double) b[i];
    }
    return sum_ref > 0.0 ? sum_err / sum_ref : sum_err;
}

static float host_e8m0_to_fp32(uint8_t e) {
    const uint32_t bits = (e == 0) ? 0x00400000u : ((uint32_t) e << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static int host_dp4a(int a, int b, int c) {
    int sum = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = (int8_t) ((a >> (8 * i)) & 0xFF);
        const int8_t sb = (int8_t) ((b >> (8 * i)) & 0xFF);
        sum += (int) sa * (int) sb;
    }
    return sum;
}

static int host_dp4a_u8s8(uint32_t a, int b, int c) {
    int sum = c;
    for (int i = 0; i < 4; ++i) {
        const int ua = (int) ((a >> (8 * i)) & 0xFFu);
        const int sb = (int) ((int8_t) ((b >> (8 * i)) & 0xFF));
        sum += ua * sb;
    }
    return sum;
}

// Exact host mirror of CUDA warp_reduce_sum<32> (XOR butterfly 16, 8, 4, 2, 1)
static float host_warp_reduce_sum_32(const float in[32]) {
    float v[32];
    std::memcpy(v, in, 32 * sizeof(float));
    for (int offset = 16; offset > 0; offset >>= 1) {
        float nxt[32];
        for (int lane = 0; lane < 32; ++lane) {
            nxt[lane] = v[lane] + v[lane ^ offset];
        }
        std::memcpy(v, nxt, 32 * sizeof(float));
    }
    return v[0];
}

// =================================================================================================
// 1. Exhaustive 65,536-pattern test of 6-PRMT MXFP4 register-constant decoder
// =================================================================================================
static int test_mxfp4_decoder_exhaustive() {
    static const int8_t ref_lut[16] = {
         0,  1,  2,  3,  4,  6,  8, 12,
         0, -1, -2, -3, -4, -6, -8, -12,
    };
    for (uint32_t half = 0; half < 65536u; ++half) {
        const uint32_t q4 = half | ((half ^ 0xA55Au) << 16);
        uint32_t out_x = 0, out_y = 0;
        nano_mmid2_host_mxfp4_decode_interleaved(q4, out_x, out_y);
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte_in = (uint8_t) ((q4 >> (8 * b)) & 0xFFu);
            const int8_t exp_lo = ref_lut[byte_in & 0x0Fu];
            const int8_t exp_hi = ref_lut[byte_in >> 4];
            const uint32_t word = (b < 2) ? out_x : out_y;
            const int shift = (b & 1) * 16;
            const int8_t got_lo = (int8_t) ((word >> (shift + 0)) & 0xFFu);
            const int8_t got_hi = (int8_t) ((word >> (shift + 8)) & 0xFFu);
            CHECK(got_lo == exp_lo && got_hi == exp_hi,
                  "mxfp4 decode mismatch q4=0x%08x b=%d got=(%d,%d) exp=(%d,%d)",
                  q4, b, (int) got_lo, (int) got_hi, (int) exp_lo, (int) exp_hi);
        }
    }
    return 0;
}

// =================================================================================================
// 2. Exhaustive 17-byte SMEM funnelshift extractor across all residues & boundaries
// =================================================================================================
static int test_mxfp4_extract_exhaustive() {
    constexpr int MAX_BLKS = 128;
    std::vector<uint32_t> words(MAX_BLKS * NANO_MXFP4_BLK_BYTES / sizeof(uint32_t));
    uint8_t * raw = reinterpret_cast<uint8_t *>(words.data());
    for (int b = 0; b < MAX_BLKS; ++b) {
        uint8_t * bp = raw + b * NANO_MXFP4_BLK_BYTES;
        bp[0] = (uint8_t) ((b * 37 + 11) & 0xFF);
        for (int j = 0; j < 16; ++j) {
            bp[1 + j] = (uint8_t) ((b * 13 + j * 29 + 5) & 0xFF);
        }
    }
    const uint32_t * sb_u32 = words.data();
    for (int b = 0; b < MAX_BLKS; ++b) {
        const uint8_t * bp = raw + b * NANO_MXFP4_BLK_BYTES;
        for (int half = 0; half < 2; ++half) {
            uint8_t e = 0;
            uint32_t q0 = 0, q1 = 0;
            nano_mmid2_host_mxfp4_extract_half(sb_u32, b, half, e, q0, q1);
            uint32_t exp_q0 = 0, exp_q1 = 0;
            std::memcpy(&exp_q0, bp + 1 + half * 8 + 0, 4);
            std::memcpy(&exp_q1, bp + 1 + half * 8 + 4, 4);
            CHECK(e == bp[0] && q0 == exp_q0 && q1 == exp_q1,
                  "extract mismatch blk=%d half=%d e=(%u/%u) q0=(0x%08x/0x%08x) q1=(0x%08x/0x%08x)",
                  b, half, e, bp[0], q0, exp_q0, q1, exp_q1);
        }
    }
    // Also verify swizzle index bijection on [0..31]
    bool seen[32] = {};
    for (int j = 0; j < 32; ++j) {
        const int sw = nano_mmid2_q8_swizzle_idx(j);
        CHECK(sw >= 0 && sw < 32 && !seen[sw], "swizzle collision at j=%d -> %d", j, sw);
        seen[sw] = true;
    }
    return 0;
}

// =================================================================================================
// 3. Exhaustive nano_mmid2_classify contract matrix
// =================================================================================================
static nano_mmid2_desc make_valid_desc(ggml_type wt, int64_t K, int64_t M, int64_t n_exp, int64_t n_ids, int64_t n_tok, bool bcast_x) {
    nano_mmid2_desc d = {};
    d.nano = true;
    d.wtype = wt;
    d.xtype = GGML_TYPE_F32;
    d.ytype = GGML_TYPE_F32;
    d.itype = GGML_TYPE_I32;
    d.K = K; d.M = M; d.n_exp = n_exp; d.ne03 = 1;
    d.ne10 = K; d.ne11 = bcast_x ? 1 : n_ids; d.ne12 = n_tok; d.ne13 = 1;
    d.n_ids = n_ids; d.n_tok = n_tok;
    d.ne0 = M; d.ne1 = n_ids; d.ne2 = n_tok; d.ne3 = 1;
    if (wt == GGML_TYPE_MXFP4) {
        d.w_nb0 = NANO_MXFP4_BLK_BYTES;
        d.w_nb1 = (size_t) (K / 32) * NANO_MXFP4_BLK_BYTES;
        d.w_nb2 = d.w_nb1 * (size_t) M;
    } else {
        const int span = ggml_aif25_v3_span(wt);
        const size_t tb = ggml_type_size(wt); // 82 for AIF25_V3, 42 for AIF25_V3_128
        d.w_nb0 = tb;
        d.w_nb1 = (size_t) (K / span) * tb;
        d.w_nb2 = d.w_nb1 * (size_t) M;
    }
    d.w_nb3 = d.w_nb2 * (size_t) n_exp;
    d.x_nb0 = sizeof(float);
    d.x_nb1 = (size_t) K * sizeof(float);
    d.x_nb2 = d.x_nb1 * (size_t) d.ne11;
    d.y_nb0 = sizeof(float);
    d.y_nb1 = (size_t) M * sizeof(float);
    d.y_nb2 = d.y_nb1 * (size_t) n_ids;
    d.i_nb0 = sizeof(int32_t);
    d.i_nb1 = (size_t) n_ids * sizeof(int32_t);
    d.w_addr = 0x10000u;
    d.w_is_host = false;
    d.has_extra_src  = false;
    return d;
}

static int test_classifier_contract() {
    const nano_mmid2_policy all_on   = { true, true, true,  NANO_MMID2_MXFP4_MAX_TOK_SM86, false, true, NANO_MMID2_MAX_TOK };
    const nano_mmid2_policy only_mx  = { true, false, true, NANO_MMID2_MXFP4_MAX_TOK_SM86, false, true, NANO_MMID2_MAX_TOK };
    const nano_mmid2_policy only_aif = { false, true, true, NANO_MMID2_MXFP4_MAX_TOK_SM86, false, true, NANO_MMID2_MAX_TOK };
    const nano_mmid2_policy aif_off  = { true, true, false, NANO_MMID2_MXFP4_MAX_TOK_SM86, false, true, NANO_MMID2_MAX_TOK };
    const nano_mmid2_policy up_only  = { true, true, true,  NANO_MMID2_MXFP4_MAX_TOK_SM86 };
    const nano_mmid2_policy aif_n0   = { true, true, true,  NANO_MMID2_MXFP4_MAX_TOK_SM86, false, false, 0 };
    const nano_mmid2_policy lg_cap5  = { true, true, true,  NANO_MMID2_MXFP4_MAX_TOK_SM86, false, true,  5 };

    auto experimental = all_on;
    experimental.test_shapes = true;

    // All 8 valid primary routes
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,    768, 4096, 512, 10, 1, true),  all_on, true) == NANO_MMID2_ROUTE_MXFP4_SMALL_T1, "mxfp4 small t1");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,    768, 4096, 512, 10, 7, true),  all_on, true) == NANO_MMID2_ROUTE_MXFP4_SMALL_TN, "mxfp4 small tn (N=7)");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,   4096,  768, 512, 10, 1, false), all_on, true) == NANO_MMID2_ROUTE_MXFP4_LARGE_T1, "mxfp4 large t1");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,   4096,  768, 512, 10, 7, false), all_on, true) == NANO_MMID2_ROUTE_MXFP4_LARGE_TN, "mxfp4 large tn (N=7)");
    // P0-2: MXFP4 N=8 exceeds sm_86 get_mmvq_mmid_max_batch (7) and must fall back to stock MMQ
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,    768, 4096, 512, 10, 8, true),  all_on, true) == NANO_MMID2_ROUTE_NONE, "mxfp4 small N=8 must fall back to MMQ");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,   4096,  768, 512, 10, 8, false), all_on, true) == NANO_MMID2_ROUTE_NONE, "mxfp4 large N=8 must fall back to MMQ");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 4096, 512, 10, 1, true),  all_on, true) == NANO_MMID2_ROUTE_AIF25_SMALL_T1, "aif25 small t1");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 4096, 512, 10, 8, true),  all_on, true) == NANO_MMID2_ROUTE_AIF25_SMALL_TN, "aif25 small tn");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3,4096,  768, 512, 10, 1, false), all_on, true) == NANO_MMID2_ROUTE_AIF25_LARGE_T1, "aif25 large t1");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3,4096,  768, 512, 10, 8, false), all_on, true) == NANO_MMID2_ROUTE_AIF25_LARGE_TN, "aif25 large tn");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3_128, 768, 4096, 512, 10, 1, true), all_on, true) == NANO_MMID2_ROUTE_AIF25_SMALL_T1, "aif25_128 small t1");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3_128,4096, 768, 512, 10, 6, false), all_on, true) == NANO_MMID2_ROUTE_AIF25_LARGE_TN, "aif25_128 large tn");

    // Policy isolation
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,    768, 4096, 512, 10, 1, true),  only_aif, true) == NANO_MMID2_ROUTE_NONE, "mxfp4 disabled");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 4096, 512, 10, 1, true),  only_mx,  true) == NANO_MMID2_ROUTE_NONE, "aif25 disabled");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 4096, 512, 10, 1, true),  aif_off,  true) == NANO_MMID2_ROUTE_NONE, "aif25 master off");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,    768, 4096, 512, 10, 1, true),  aif_off,  true) == NANO_MMID2_ROUTE_MXFP4_SMALL_T1, "mxfp4 unaffected by aif25 master off");

    // Default UP-only policy: allow_large=false, aif25_small_max_tok=5
    CHECK(up_only.allow_large == false, "default allow_large must be false");
    CHECK(up_only.aif25_small_max_tok == 5, "default aif25_small_max_tok must be 5");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4, 768, 4096, 512, 10, 1, true), up_only, true) == NANO_MMID2_ROUTE_MXFP4_SMALL_T1, "up_only mxfp4 n=1");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4, 768, 4096, 512, 10, 7, true), up_only, true) == NANO_MMID2_ROUTE_MXFP4_SMALL_TN, "up_only mxfp4 n=7");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4, 768, 4096, 512, 10, 8, true), up_only, true) == NANO_MMID2_ROUTE_NONE, "up_only mxfp4 n=8");
    for (ggml_type type : { GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128 }) {
        CHECK(nano_mmid2_classify(make_valid_desc(type, 768, 4096, 512, 10, 1, true), up_only, true) == NANO_MMID2_ROUTE_AIF25_SMALL_T1, "up_only aif25 n=1");
        CHECK(nano_mmid2_classify(make_valid_desc(type, 768, 4096, 512, 10, 5, true), up_only, true) == NANO_MMID2_ROUTE_AIF25_SMALL_TN, "up_only aif25 n=5");
        for (int n = 6; n <= 8; ++n) {
            CHECK(nano_mmid2_classify(make_valid_desc(type, 768, 4096, 512, 10, n, true), up_only, true) == NANO_MMID2_ROUTE_NONE, "up_only aif25 n=%d must fall back", n);
        }
        CHECK(nano_mmid2_classify(make_valid_desc(type, 768, 4096, 512, 10, 1, true), aif_n0, true) == NANO_MMID2_ROUTE_NONE, "aif25_max_n=0 disables aif25 small");
    }
    for (ggml_type type : { GGML_TYPE_MXFP4, GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128 }) {
        CHECK(nano_mmid2_classify(make_valid_desc(type, 4096, 768, 512, 10, 1, false), up_only, true) == NANO_MMID2_ROUTE_NONE, "up_only large n=1 must fall back");
        CHECK(nano_mmid2_classify(make_valid_desc(type, 4096, 768, 512, 10, 4, false), up_only, true) == NANO_MMID2_ROUTE_NONE, "up_only large n=4 must fall back");
        // 1:3 split-card DOWN (K=1024 hits small-K geometry) is also gated off under default UP-only policy.
        auto down1k = make_valid_desc(type, 1024, 768, 384, 10, 1, false);
        down1k.bucket = true;
        CHECK(nano_mmid2_classify(down1k, up_only, true) == NANO_MMID2_ROUTE_NONE, "up_only split down K=1024 must fall back");
        CHECK(nano_mmid2_classify(down1k, all_on,  true) != NANO_MMID2_ROUTE_NONE, "all_on split down K=1024 allowed");
    }
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4, 768, 4096, 512, 10, 1, true), aif_n0, true) == NANO_MMID2_ROUTE_MXFP4_SMALL_T1, "aif25_max_n=0 leaves mxfp4 on");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 4096, 768, 512, 10, 8, false), lg_cap5, true) == NANO_MMID2_ROUTE_AIF25_LARGE_TN, "allow_large ignores small_max_tok");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 4096, 512, 10, 5, true), lg_cap5, true) == NANO_MMID2_ROUTE_AIF25_SMALL_TN, "lg_cap5 aif25 small n=5 ok");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 4096, 512, 10, 6, true), lg_cap5, true) == NANO_MMID2_ROUTE_NONE, "lg_cap5 aif25 small n=6 falls back");

    // Generalized UP-only contract: non-Nano shapes with aligned K/M/n_ids/n_exp are accepted for UP (ne11==1),
    // while DOWN (ne11==n_ids > 1) stays gated behind allow_large=true.
    for (ggml_type type : { GGML_TYPE_MXFP4, GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128 }) {
        for (int ffn : { 1024, 1536, 2048, 3072, 4096 }) {
            auto up   = make_valid_desc(type, 768, ffn, 512, 10, 3, true);
            up.nano   = false;
            auto down = make_valid_desc(type, ffn, 768, 384, 10, 2, false);
            down.nano = false;
            CHECK(nano_mmid2_classify(up, up_only, true) != NANO_MMID2_ROUTE_NONE, "generalized UP rejected");
            CHECK(nano_mmid2_classify(up, all_on,  true) != NANO_MMID2_ROUTE_NONE, "split up rejected");
            CHECK(nano_mmid2_classify(down, up_only, true) == NANO_MMID2_ROUTE_NONE, "DOWN must fall back under up_only");
            if (ffn >= 2048 || ffn == 1024) {
                CHECK(nano_mmid2_classify(down, all_on, true) != NANO_MMID2_ROUTE_NONE, "allow_large down rejected");
            }
        }
        auto gen_up = make_valid_desc(type, 512, 1536, 64, 8, 2, true);
        gen_up.nano = false;
        CHECK(nano_mmid2_classify(gen_up, up_only, true) != NANO_MMID2_ROUTE_NONE, "non-Nano K=512 M=1536 n_ids=8 n_exp=64 UP must be accepted");
        auto gen_down = make_valid_desc(type, 512, 1536, 64, 8, 2, false);
        gen_down.nano = false;
        CHECK(nano_mmid2_classify(gen_down, up_only, true) == NANO_MMID2_ROUTE_NONE, "non-Nano K=512 DOWN must be rejected under up_only");
        CHECK(nano_mmid2_classify(gen_down, all_on, true) != NANO_MMID2_ROUTE_NONE, "non-Nano K=512 DOWN accepted under all_on");
        auto bank = make_valid_desc(type, 4096, 768, 9001, 10, 4, false);
        bank.cache_bank = true;
        CHECK(nano_mmid2_classify(bank, up_only, true) == NANO_MMID2_ROUTE_NONE, "large DOWN cache bank rejected under up_only");
        CHECK(nano_mmid2_classify(bank, all_on, true) != NANO_MMID2_ROUTE_NONE, "large DOWN cache bank accepted under all_on");
        // Out-of-envelope shape rejections (replace legacy hardcoded Nano-only checks with exact mathematical guards)
        CHECK(nano_mmid2_classify(make_valid_desc(type, 768, 4097, 64, 8, 1, true), all_on, true) == NANO_MMID2_ROUTE_NONE, "M > 4096 rejected");
        CHECK(nano_mmid2_classify(make_valid_desc(type, 768, 1,    64, 8, 1, true), all_on, true) == NANO_MMID2_ROUTE_NONE, "M <= 1 rejected");
        CHECK(nano_mmid2_classify(make_valid_desc(type, 768, 64, 65536, 8, 1, true), all_on, true) == NANO_MMID2_ROUTE_NONE, "n_exp > 65535 rejected");
        CHECK(nano_mmid2_classify(make_valid_desc(type, 768, 64,    4, 8, 1, true), all_on, true) == NANO_MMID2_ROUTE_NONE, "n_ids > n_exp rejected");
        auto bad_ne11 = make_valid_desc(type, 768, 64, 64, 8, 1, true);
        bad_ne11.ne11 = 2;
        bad_ne11.x_nb2 = bad_ne11.x_nb1 * 2;
        CHECK(nano_mmid2_classify(bad_ne11, all_on, true) == NANO_MMID2_ROUTE_NONE, "ne11 != 1 && ne11 != n_ids rejected");
    }
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4, 384, 64, 64, 8, 1, true), all_on, true) == NANO_MMID2_ROUTE_NONE, "MXFP4 K=384 (nb=12 %% 8 != 0) rejected");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4, 2304, 64, 64, 8, 1, false), all_on, true) == NANO_MMID2_ROUTE_NONE, "MXFP4 large K=2304 (nb=72 %% 16 != 0) rejected");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 40, 64, 8, 1, true), all_on, true) == NANO_MMID2_ROUTE_NONE, "AIF25 M %% 16 != 0 rejected");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4, 4096, 1, 512, 10, 1, true), experimental, true) == NANO_MMID2_ROUTE_NONE, "indexed rows");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 64, 64, 43, 3, true), experimental, true) == NANO_MMID2_ROUTE_NONE, "129 routes");
    const auto valid = make_valid_desc(GGML_TYPE_MXFP4, 768, 4096, 512, 10, 4, true);
    for (auto field : { &nano_mmid2_desc::K, &nano_mmid2_desc::M, &nano_mmid2_desc::n_ids, &nano_mmid2_desc::n_exp, &nano_mmid2_desc::n_tok }) {
        auto d = valid;
        d.*field = INT64_MAX;
        CHECK(nano_mmid2_classify(d, experimental, true) == NANO_MMID2_ROUTE_NONE, "oversized dimension");
    }
    for (auto field : { &nano_mmid2_desc::i_nb1, &nano_mmid2_desc::x_nb1, &nano_mmid2_desc::x_nb2,
                        &nano_mmid2_desc::y_nb1, &nano_mmid2_desc::y_nb2, &nano_mmid2_desc::w_nb2 }) {
        auto d = valid;
        d.*field = SIZE_MAX - 15;
        CHECK(nano_mmid2_classify(d, all_on, true) == NANO_MMID2_ROUTE_NONE, "oversized stride");
        d.*field = 0;
        CHECK(nano_mmid2_classify(d, all_on, true) == NANO_MMID2_ROUTE_NONE, "overlapping rows");
    }

    // Boundary & rejection checks
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 4096, 512, 16, 8, true), experimental, true) == NANO_MMID2_ROUTE_AIF25_SMALL_TN, "aif25 n_routes=128 ok");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 4096, 512, 17, 8, true), experimental, true) == NANO_MMID2_ROUTE_NONE, "aif25 n_routes=136 rejected");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 768, 4096,  10, 10, 8, true), experimental, true) == NANO_MMID2_ROUTE_NONE, "aif25 avg_tok=8.0>6.0 rejected");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,    768, 4096, 512, 18, 7, true), experimental, true) == NANO_MMID2_ROUTE_MXFP4_SMALL_TN, "mxfp4 n_routes=126 ok");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,    768, 4096, 512, 19, 7, true), experimental, true) == NANO_MMID2_ROUTE_NONE, "mxfp4 n_routes=133 rejected");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,    768, 4096, 512,  4, 9, true), experimental, true) == NANO_MMID2_ROUTE_NONE, "n_tok=9 rejected");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4, 768,   33,  16,  4, 1, true), experimental, true) == NANO_MMID2_ROUTE_NONE, "odd M small-K rejected");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_MXFP4,4096,   33,  16,  4, 1, false),experimental, true) == NANO_MMID2_ROUTE_MXFP4_LARGE_T1, "odd M large-K ok");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 1536, 64, 16, 4, 1, true), experimental, true) == NANO_MMID2_ROUTE_NONE, "aif25 nch=12 rejected");
    CHECK(nano_mmid2_classify(make_valid_desc(GGML_TYPE_AIF25_V3, 6144, 48, 16, 4, 4, false),experimental, true) == NANO_MMID2_ROUTE_AIF25_LARGE_TN, "aif25 K=6144 ok");

    // Alignment, host buffer, src3, strided view, non-contig ids, null data
    {
        auto d = make_valid_desc(GGML_TYPE_MXFP4, 768, 64, 16, 4, 1, true);
        d.w_addr = 0x10008u;
        CHECK(nano_mmid2_classify(d, experimental, true) == NANO_MMID2_ROUTE_NONE, "unaligned w_addr rejected");
        d.w_addr = 0;
        CHECK(nano_mmid2_classify(d, experimental, true) == NANO_MMID2_ROUTE_NONE, "null w_addr rejected when required");
        CHECK(nano_mmid2_classify(d, experimental, false) == NANO_MMID2_ROUTE_MXFP4_SMALL_T1, "null w_addr ok during support check");
        d.w_addr = 0x10000u; d.w_is_host = true;
        CHECK(nano_mmid2_classify(d, experimental, true) == NANO_MMID2_ROUTE_NONE, "host buffer rejected");
        d.w_is_host = false; d.has_extra_src = true;
        CHECK(nano_mmid2_classify(d, experimental, true) == NANO_MMID2_ROUTE_NONE, "src3 rejected");
        d.has_extra_src = false; d.w_nb2 += 16 * d.w_nb1; d.w_nb3 = d.w_nb2 * d.n_exp; d.i_nb1 = 16 * sizeof(int32_t);
        CHECK(nano_mmid2_classify(d, experimental, true) == NANO_MMID2_ROUTE_MXFP4_SMALL_T1, "strided view + strided ids ok");
    }
    return 0;
}

// =================================================================================================
// 3b. Real GGML tensor metadata classifier test (proves real as->nb[0] == 82 / 42 engages AIF25)
// =================================================================================================
static int test_classifier_real_ggml_tensors() {
    const nano_mmid2_policy all_on = { true, true, true, NANO_MMID2_MXFP4_MAX_TOK_SM86, false, true, NANO_MMID2_MAX_TOK };
    struct tc {
        ggml_type wt;
        int64_t   K, M, n_exp, n_ids, n_tok;
        bool      bcast_x;
        size_t    exp_nb0;
        nano_mmid2_route exp_route;
    };
    const tc cases[] = {
        { GGML_TYPE_MXFP4,        768, 4096, 512, 10, 1, true,  17, NANO_MMID2_ROUTE_MXFP4_SMALL_T1 },
        { GGML_TYPE_MXFP4,       4096,  768, 512, 10, 4, false, 17, NANO_MMID2_ROUTE_MXFP4_LARGE_TN },
        { GGML_TYPE_AIF25_V3,     768, 4096, 512, 10, 1, true,  82, NANO_MMID2_ROUTE_AIF25_SMALL_T1 },
        { GGML_TYPE_AIF25_V3,     768, 4096, 512, 10, 4, true,  82, NANO_MMID2_ROUTE_AIF25_SMALL_TN },
        { GGML_TYPE_AIF25_V3,    4096,  768, 512, 10, 1, false, 82, NANO_MMID2_ROUTE_AIF25_LARGE_T1 },
        { GGML_TYPE_AIF25_V3,    4096,  768, 512, 10, 4, false, 82, NANO_MMID2_ROUTE_AIF25_LARGE_TN },
        { GGML_TYPE_AIF25_V3_128, 768, 4096, 512, 10, 1, true,  42, NANO_MMID2_ROUTE_AIF25_SMALL_T1 },
        { GGML_TYPE_AIF25_V3_128, 768, 4096, 512, 10, 4, true,  42, NANO_MMID2_ROUTE_AIF25_SMALL_TN },
        { GGML_TYPE_AIF25_V3_128,4096,  768, 512, 10, 1, false, 42, NANO_MMID2_ROUTE_AIF25_LARGE_T1 },
        { GGML_TYPE_AIF25_V3_128,4096,  768, 512, 10, 4, false, 42, NANO_MMID2_ROUTE_AIF25_LARGE_TN },
    };

    for (const auto & c : cases) {
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        CHECK(ctx != nullptr, "ggml_init failed");
        ggml_tensor * as  = ggml_new_tensor_3d(ctx, c.wt, c.K, c.M, c.n_exp);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, c.bcast_x ? 1 : c.n_ids, c.n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_ids, c.n_tok);
        ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);

        // Generalized classifier accepts eligible shapes without requiring GGML_MMID_NANO_TAG
        CHECK(nano_mmid2_classify(nano_mmid2_desc_from_tensor(out, false), all_on, false) == c.exp_route, "generalized real tensor rejected");
        ggml_set_name(as, "moe_cache.blk.0.ffn_up_exps_hot.weight");
        CHECK(nano_mmid2_classify(nano_mmid2_desc_from_tensor(out, false), all_on, false) == c.exp_route, "generalized cache tensor rejected");
        ggml_set_name(as, "as");
        out->op_params[GGML_MMID_NANO_PARAM] = GGML_MMID_NANO_TAG;
        CHECK(as->nb[0] == c.exp_nb0, "real GGML nb[0] mismatch for %s: got %zu exp %zu",
              ggml_type_name(c.wt), as->nb[0], c.exp_nb0);
        nano_mmid2_desc d = nano_mmid2_desc_from_tensor(out, false);
        d.w_addr = 0x10000u; // non-null aligned device pointer stand-in
        const auto got = nano_mmid2_classify(d, all_on, true);
        CHECK(got == c.exp_route,
              "real GGML tensor classify failed for %s K=%lld M=%lld N=%lld nb0=%zu: got %d exp %d",
              ggml_type_name(c.wt), (long long) c.K, (long long) c.M, (long long) c.n_tok,
              as->nb[0], (int) got, (int) c.exp_route);

        for (int i = 3; i < GGML_MAX_SRC; ++i) {
            out->src[i] = b;
            CHECK(nano_mmid2_classify(nano_mmid2_desc_from_tensor(out, false), all_on, false) == NANO_MMID2_ROUTE_NONE, "extra operand %d", i);
            out->src[i] = nullptr;
        }

        if (ggml_is_aif25_v3(c.wt)) {
            // Bogus slab-size nb[0] (1312 or 672) must be rejected
            d.w_nb0 = (c.wt == GGML_TYPE_AIF25_V3) ? AIF25_V3_SPAN256_BYTES : AIF25_V3_SPAN128_BYTES;
            CHECK(nano_mmid2_classify(d, all_on, true) == NANO_MMID2_ROUTE_NONE,
                  "bogus slab-size w_nb0=%zu must be rejected for %s", d.w_nb0, ggml_type_name(c.wt));
        }
        ggml_free(ctx);
    }
    return 0;
}

// =================================================================================================
// 4. Bit-exact (0-ULP) CPU emulation of MXFP4 small-K & large-K vs exact stock mul_mat_vec_q / moe
// =================================================================================================
static void host_quant_q8_1(const float * x_blk, int8_t qs_lin[32], int8_t qs_swz[32], ggml_fp16_t & d_h) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        amax = std::max(amax, std::fabs(x_blk[i]));
    }
    const float d = amax / 127.0f;
    d_h = ggml_fp32_to_fp16(d);
    for (int i = 0; i < 32; ++i) {
        const int8_t q = (amax == 0.0f) ? (int8_t) 0 : (int8_t) std::round(x_blk[i] / d);
        qs_lin[i] = q;
        qs_swz[nano_mmid2_q8_swizzle_idx(i)] = q;
    }
}

static void host_stock_mxfp4_row(
        const uint8_t * w_row, const float * x_row, int K, bool multi_tok, float & out_val) {
    static const int8_t kvalues[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
    const int nb = K / 32;
    std::vector<int8_t> xq((size_t) nb * 32);
    std::vector<ggml_fp16_t> xd((size_t) nb);
    int8_t dummy_swz[32];
    for (int b = 0; b < nb; ++b) {
        host_quant_q8_1(x_row + b * 32, xq.data() + b * 32, dummy_swz, xd[b]);
    }
    if (!multi_tok) {
        // Stock mul_mat_vec_q (N=1): 4 warps, blocks_per_iter = 64, per-lane cross-warp FADD -> warp_reduce_sum<32>
        float w_acc[4][32] = {};
        for (int warp = 0; warp < 4; ++warp) {
            for (int lane = 0; lane < 32; ++lane) {
                const int half = lane & 1;
                const int tid  = warp * 32 + lane;
                float tmp = 0.0f;
                for (int kbx = tid / 2; kbx < nb; kbx += 64) {
                    const uint8_t * bp = w_row + kbx * 17;
                    int sumi = 0;
                    for (int l = 0; l < 2; ++l) {
                        const int iqs = half * 2 + l;
                        for (int byte_i = 0; byte_i < 4; ++byte_i) {
                            const uint8_t qbyte = bp[1 + iqs * 4 + byte_i];
                            const int8_t vx = kvalues[qbyte & 0x0F];
                            const int8_t vy = kvalues[qbyte >> 4];
                            sumi += (int) vx * (int) xq[kbx * 32 + iqs * 4 + byte_i];
                            sumi += (int) vy * (int) xq[kbx * 32 + (iqs + 4) * 4 + byte_i];
                        }
                    }
                    const float d = (host_e8m0_to_fp32(bp[0]) * 0.5f) * ggml_fp16_to_fp32(xd[kbx]);
                    tmp = std::fmaf(d, (float) sumi, tmp);
                }
                w_acc[warp][lane] = tmp;
            }
        }
        float lane_sum[32];
        for (int lane = 0; lane < 32; ++lane) {
            float v = w_acc[0][lane];
            v += w_acc[1][lane];
            v += w_acc[2][lane];
            v += w_acc[3][lane];
            lane_sum[lane] = v;
        }
        out_val = host_warp_reduce_sum_32(lane_sum);
    } else {
        // Stock mul_mat_vec_q_moe (N=2..7): 1 warp, blocks_per_iter = 16, FFMA loop -> warp_reduce_sum<32>
        float lane_sum[32] = {};
        for (int lane = 0; lane < 32; ++lane) {
            const int half = lane & 1;
            float tmp = 0.0f;
            for (int kbx = lane / 2; kbx < nb; kbx += 16) {
                const uint8_t * bp = w_row + kbx * 17;
                int sumi = 0;
                for (int l = 0; l < 2; ++l) {
                    const int iqs = half * 2 + l;
                    for (int byte_i = 0; byte_i < 4; ++byte_i) {
                        const uint8_t qbyte = bp[1 + iqs * 4 + byte_i];
                        const int8_t vx = kvalues[qbyte & 0x0F];
                        const int8_t vy = kvalues[qbyte >> 4];
                        sumi += (int) vx * (int) xq[kbx * 32 + iqs * 4 + byte_i];
                        sumi += (int) vy * (int) xq[kbx * 32 + (iqs + 4) * 4 + byte_i];
                    }
                }
                const float d = (host_e8m0_to_fp32(bp[0]) * 0.5f) * ggml_fp16_to_fp32(xd[kbx]);
                tmp = std::fmaf(d, (float) sumi, tmp);
            }
            lane_sum[lane] = tmp;
        }
        out_val = host_warp_reduce_sum_32(lane_sum);
    }
}

static void host_nano_mxfp4_row(
        const uint8_t * w_row, const float * x_row, int K, bool multi_tok, float & out_val) {
    const int nb = K / 32;
    std::vector<uint8_t> padded((size_t) nb * 17 + 16, 0);
    std::memcpy(padded.data(), w_row, (size_t) nb * 17);
    const uint32_t * sb_u32 = reinterpret_cast<const uint32_t *>(padded.data());

    std::vector<int8_t> xq((size_t) nb * 32);
    std::vector<ggml_fp16_t> xd((size_t) nb);
    int8_t dummy_lin[32];
    for (int b = 0; b < nb; ++b) {
        host_quant_q8_1(x_row + b * 32, dummy_lin, xq.data() + b * 32, xd[b]);
    }

    auto dot_half = [&](int blk, int half, float & d_out, int & sumi_out) {
        uint8_t e = 0; uint32_t q0 = 0, q1 = 0;
        nano_mmid2_host_mxfp4_extract_half(sb_u32, blk, half, e, q0, q1);
        uint32_t v0x = 0, v0y = 0, v1x = 0, v1y = 0;
        nano_mmid2_host_mxfp4_decode_interleaved(q0, v0x, v0y);
        nano_mmid2_host_mxfp4_decode_interleaved(q1, v1x, v1y);
        int x4[4];
        std::memcpy(x4, xq.data() + blk * 32 + half * 16, 16);
        int sumi = host_dp4a((int) v0x, x4[0], 0);
        sumi     = host_dp4a((int) v0y, x4[1], sumi);
        sumi     = host_dp4a((int) v1x, x4[2], sumi);
        sumi     = host_dp4a((int) v1y, x4[3], sumi);
        d_out    = (host_e8m0_to_fp32(e) * 0.5f) * ggml_fp16_to_fp32(xd[blk]);
        sumi_out = sumi;
    };

    if (nb < 64) {
        // Lever 1: small-K (both NB=24 specialized & general NB<64 share the identical lane math)
        float lane_acc[32] = {};
        for (int lane = 0; lane < 32; ++lane) {
            const int half = lane & 1;
            float acc = 0.0f;
            for (int k0 = 0; k0 < nb; k0 += 16) {
                const int blk = k0 + (lane >> 1);
                if (blk < nb) {
                    float d = 0.0f; int sumi = 0;
                    dot_half(blk, half, d, sumi);
                    if (multi_tok) {
                        acc = std::fmaf(d, (float) sumi, acc);
                    } else {
                        acc = acc + std::fmaf(d, (float) sumi, 0.0f);
                    }
                }
            }
            lane_acc[lane] = acc;
        }
        out_val = host_warp_reduce_sum_32(lane_acc);
    } else if (!multi_tok) {
        // Lever 2a: large-K N=1 (4-warp cooperative-K stepping by 64 -> per-lane FADD -> warp_reduce_sum<32>)
        float w_acc[4][32] = {};
        for (int k_chunk = 0; k_chunk < nb; k_chunk += 128) {
            const int cblks = std::min(128, nb - k_chunk);
            const int n_kstrips = (cblks + 63) >> 6;
            for (int ks = 0; ks < n_kstrips; ++ks) {
                const int sblks = std::min(64, cblks - ks * 64);
                for (int warp = 0; warp < 4; ++warp) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int w_blk_off = warp * 16 + (lane >> 1);
                        if (w_blk_off < sblks) {
                            float d = 0.0f; int sumi = 0;
                            dot_half(k_chunk + ks * 64 + w_blk_off, lane & 1, d, sumi);
                            w_acc[warp][lane] = std::fmaf(d, (float) sumi, w_acc[warp][lane]);
                        }
                    }
                }
            }
        }
        float lane_sum[32];
        for (int lane = 0; lane < 32; ++lane) {
            float v = w_acc[0][lane];
            v += w_acc[1][lane];
            v += w_acc[2][lane];
            v += w_acc[3][lane];
            lane_sum[lane] = v;
        }
        out_val = host_warp_reduce_sum_32(lane_sum);
    } else {
        // Lever 2b: large-K N=2..8 (warp-independent 32-block chunks -> 16-block FFMA loop -> warp_reduce_sum<32>)
        float lane_acc[32] = {};
        for (int k0 = 0; k0 < nb; k0 += 32) {
            const int cblks = std::min(32, nb - k0);
            for (int lane = 0; lane < 32; ++lane) {
                const int b_lo = lane >> 1;
                const int half = lane & 1;
                float d = 0.0f; int sumi = 0;
                dot_half(k0 + b_lo, half, d, sumi);
                lane_acc[lane] = std::fmaf(d, (float) sumi, lane_acc[lane]);
                if (cblks > 16) {
                    dot_half(k0 + 16 + b_lo, half, d, sumi);
                    lane_acc[lane] = std::fmaf(d, (float) sumi, lane_acc[lane]);
                }
            }
        }
        out_val = host_warp_reduce_sum_32(lane_acc);
    }
}

static int test_mxfp4_bit_exact_emulation() {
    const int Ks[] = { 512, 768, 1024, 1536, 2048, 3072, 4096, 6144 };
    for (int K : Ks) {
        const int nb = K / 32;
        std::vector<uint8_t> w_row((size_t) nb * 17);
        for (int b = 0; b < nb; ++b) {
            uint8_t * bp = w_row.data() + b * 17;
            bp[0] = (b % 19 == 0) ? (uint8_t) 0 : (uint8_t) (118 + (next_u64() % 11));
            const uint64_t r0 = next_u64();
            const uint64_t r1 = next_u64();
            std::memcpy(bp + 1, &r0, 8);
            std::memcpy(bp + 9, &r1, 8);
        }
        std::vector<float> x_row((size_t) K);
        for (int i = 0; i < K; ++i) {
            x_row[(size_t) i] = next_f32(-2.0f, 2.0f);
        }
        for (bool multi_tok : { false, true }) {
            float ref_v = 0.0f, got_v = 0.0f;
            host_stock_mxfp4_row(w_row.data(), x_row.data(), K, multi_tok, ref_v);
            host_nano_mxfp4_row(w_row.data(), x_row.data(), K, multi_tok, got_v);
            CHECK(bit_eq(ref_v, got_v),
                  "MXFP4 emulation 0-ULP mismatch K=%d multi_tok=%d ref=%.9g got=%.9g",
                  K, (int) multi_tok, ref_v, got_v);
        }
    }
    // Concrete scale-underflow proof: for amax = 2^-20, FP16 q8_1 scale flushes to 0 while
    // stock MMQ FP32 D4 scale stays nonzero, which is why MXFP4 N=8 must fall back to MMQ.
    {
        float x_small[32];
        const float amax = std::ldexp(1.0f, -20);
        for (int i = 0; i < 32; ++i) {
            x_small[i] = amax;
        }
        int8_t qs_lin[32], qs_swz[32];
        ggml_fp16_t d_fp16 = 0;
        host_quant_q8_1(x_small, qs_lin, qs_swz, d_fp16);
        const float d_fp32 = amax / 127.0f;
        const float d_from_fp16 = ggml_fp16_to_fp32(d_fp16);
        CHECK(d_from_fp16 == 0.0f && d_fp32 > 0.0f,
              "expected amax=2^-20 to underflow FP16 scale (got %.9g) while FP32 stays nonzero (%.9g)",
              d_from_fp16, d_fp32);
        // With nonzero MXFP4 weights (e=127 -> scale 1.0, nibble=2 -> weight 1.0), FP16 gives 0 while FP32 gives nonzero
        uint8_t w_blk[17];
        w_blk[0] = 127;
        std::memset(w_blk + 1, 0x22, 16);
        float fp16_dot = 0.0f;
        host_nano_mxfp4_row(w_blk, x_small, 32, true, fp16_dot);
        int sumi = 0;
        for (int i = 0; i < 32; ++i) {
            sumi += 2 * (int) std::round(x_small[i] / d_fp32);
        }
        const float mmq_fp32_dot = (host_e8m0_to_fp32(w_blk[0]) * 0.5f) * d_fp32 * (float) sumi;
        CHECK(fp16_dot == 0.0f && mmq_fp32_dot > 0.0f,
              "scale-underflow dot mismatch: fp16_dot=%.9g mmq_fp32_dot=%.9g", fp16_dot, mmq_fp32_dot);
    }
    return 0;
}

// =================================================================================================
// 5. Bit-exact (0-ULP) CPU emulation of AIF25_V3 / AIF25_V3_128 inline WHT + exact 3-chain FFMA
// =================================================================================================
static constexpr uint32_t HOST_AIF_SIGN_BITS[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
};

static void host_inline_wht_q8(int span, const float * x, int K, std::vector<int8_t> & xq_out, std::vector<float> & xd_out, std::vector<float> & xs_out) {
    const int nch = K / 128;
    xq_out.assign((size_t) K, 0);
    xd_out.assign((size_t) nch, 0.0f);
    xs_out.assign((size_t) nch, 0.0f);

    const int nblk = K / span;
    for (int blk = 0; blk < nblk; ++blk) {
        const float * xp = x + (size_t) blk * (size_t) span;
        const int vpt = span / 32; // 4 or 8
        float v[32][8] = {};
        for (int lane = 0; lane < 32; ++lane) {
            if (span == 128) {
                const uint32_t sw = HOST_AIF_SIGN_BITS[lane >> 3] >> ((lane & 7) * 4);
                for (int i = 0; i < 4; ++i) {
                    const float f = xp[4 * lane + i];
                    v[lane][i] = ((sw >> i) & 1u) ? -f : f;
                }
            } else {
                const uint32_t sw = HOST_AIF_SIGN_BITS[lane >> 2] >> ((lane & 3) * 8);
                for (int i = 0; i < 8; ++i) {
                    const float f = xp[8 * lane + i];
                    v[lane][i] = ((sw >> i) & 1u) ? -f : f;
                }
            }
            for (int i = 0; i < vpt; i += 2) {
                const float a = v[lane][i], b = v[lane][i + 1];
                v[lane][i] = a + b; v[lane][i + 1] = a - b;
            }
            for (int i = 0; i < vpt; i += 4) {
                const float a0 = v[lane][i], b0 = v[lane][i + 2];
                const float a1 = v[lane][i + 1], b1 = v[lane][i + 3];
                v[lane][i] = a0 + b0; v[lane][i + 2] = a0 - b0;
                v[lane][i + 1] = a1 + b1; v[lane][i + 3] = a1 - b1;
            }
            if (vpt == 8) {
                for (int i = 0; i < 4; ++i) {
                    const float a = v[lane][i], b = v[lane][i + 4];
                    v[lane][i] = a + b; v[lane][i + 4] = a - b;
                }
            }
        }
        for (int mask = 1; mask < 32; mask <<= 1) {
            float nxt[32][8];
            for (int lane = 0; lane < 32; ++lane) {
                const bool hi = (lane & mask) != 0;
                for (int i = 0; i < vpt; ++i) {
                    const float other = v[lane ^ mask][i];
                    nxt[lane][i] = other + (hi ? -v[lane][i] : v[lane][i]);
                }
            }
            std::memcpy(v, nxt, sizeof(v));
        }
        const float norm = (span == 128) ? 0.08838834764831845f : 0.0625f;
        for (int lane = 0; lane < 32; ++lane) {
            for (int i = 0; i < vpt; ++i) {
                v[lane][i] *= norm;
            }
        }
        auto quant_clamp = [](float val) -> int8_t {
            const int qi = (int) std::nearbyintf(val);
            return (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
        };
        if (span == 128) {
            float amax = 0.0f;
            for (int lane = 0; lane < 32; ++lane) {
                for (int i = 0; i < 4; ++i) amax = std::max(amax, std::fabs(v[lane][i]));
            }
            const float dx = amax * (1.0f / 127.0f);
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t sum_q = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const int tw = ((lane & 3) << 3) | (lane >> 2);
                for (int i = 0; i < 4; ++i) {
                    const int8_t q = quant_clamp(v[lane][i] * id);
                    xq_out[(size_t) blk * 128 + (size_t) tw * 4 + (size_t) i] = q;
                    sum_q += (int32_t) q;
                }
            }
            xd_out[(size_t) blk] = dx;
            xs_out[(size_t) blk] = (float) sum_q * dx;
        } else {
            for (int half = 0; half < 2; ++half) {
                const int l0 = half * 16;
                float amax = 0.0f;
                for (int lane = l0; lane < l0 + 16; ++lane) {
                    for (int i = 0; i < 8; ++i) amax = std::max(amax, std::fabs(v[lane][i]));
                }
                const float dx = amax * (1.0f / 127.0f);
                const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int32_t sum_q = 0;
                const int ch = blk * 2 + half;
                for (int ll = 0; ll < 16; ++ll) {
                    const int lane = l0 + ll;
                    const int tw0 = ((ll & 1) << 4) | (ll >> 1);
                    const int tw1 = tw0 + 8;
                    for (int i = 0; i < 4; ++i) {
                        const int8_t q = quant_clamp(v[lane][i] * id);
                        xq_out[(size_t) ch * 128 + (size_t) tw0 * 4 + (size_t) i] = q;
                        sum_q += (int32_t) q;
                    }
                    for (int i = 0; i < 4; ++i) {
                        const int8_t q = quant_clamp(v[lane][4 + i] * id);
                        xq_out[(size_t) ch * 128 + (size_t) tw1 * 4 + (size_t) i] = q;
                        sum_q += (int32_t) q;
                    }
                }
                xd_out[(size_t) ch] = dx;
                xs_out[(size_t) ch] = (float) sum_q * dx;
            }
        }
    }
}

static uint32_t host_aif_decode_quad_ih3(uint32_t s0, uint32_t s1) {
    const uint32_t p0 = s0 * AIF25_V3_IH3_MUL;
    const uint32_t p1 = s1 * AIF25_V3_IH3_MUL;
    const uint32_t X  = nano_mmid2_host_byte_perm(p0, p1, 0x6723u);
    const uint32_t B1 = nano_mmid2_host_byte_perm(p0, p1, 0x5511u);
    const uint32_t g0 = B1 & 0x000F000Fu;
    const uint32_t g  = g0 | ((B1 >> 4) & 0x0F000F00u);
    const uint32_t f0 =  X       & 0x0F0F0F0Fu;
    const uint32_t f1 = (X >> 4) & 0x0F0F0F0Fu;
    return f0 + f1 + g;
}

static int32_t host_aif_eval_quarter(const uint32_t rp[10], const int8_t * xq_t32, int t) {
    const uint32_t sh0 = (uint32_t) (t & 1) << 4;
    const int w_base   = (t * 5) >> 1;
    const int w3_idx   = (w_base + 3 == 10) ? 0 : (w_base + 3);
    const uint32_t wa = rp[w_base + 0], wb = rp[w_base + 1], wc = rp[w_base + 2], wd = rp[w3_idx];
    const uint32_t u0 = nano_mmid2_host_funnelshift_r(wa, wb, sh0);
    const uint32_t u1 = nano_mmid2_host_funnelshift_r(wb, wc, sh0);
    const uint32_t u2 = nano_mmid2_host_funnelshift_r(wc, wd, sh0);
    int xw[8];
    std::memcpy(xw, xq_t32, 32);
    auto dec2 = [](uint32_t f, uint32_t & q01, uint32_t & q23) {
        q01 = host_aif_decode_quad_ih3(f & 0xFFFFu, (f >> 5) & 0xFFFFu);
        q23 = host_aif_decode_quad_ih3((f >> 10) & 0xFFFFu, (f >> 15) & 0xFFFFu);
    };
    uint32_t q01 = 0, q23 = 0;
    int dp = 0;
    dec2(u0, q01, q23);
    dp = host_dp4a_u8s8(q01, xw[0], dp); dp = host_dp4a_u8s8(q23, xw[1], dp);
    dec2(nano_mmid2_host_funnelshift_r(u0, u1, 20u), q01, q23);
    dp = host_dp4a_u8s8(q01, xw[2], dp); dp = host_dp4a_u8s8(q23, xw[3], dp);
    dec2(nano_mmid2_host_funnelshift_r(u1, u2, 8u), q01, q23);
    dp = host_dp4a_u8s8(q01, xw[4], dp); dp = host_dp4a_u8s8(q23, xw[5], dp);
    dec2(nano_mmid2_host_funnelshift_r(u1, u2, 28u), q01, q23);
    dp = host_dp4a_u8s8(q01, xw[6], dp); dp = host_dp4a_u8s8(q23, xw[7], dp);
    return dp;
}

static void host_aif25_slab_emulate(
        int span, const uint8_t * slab, const float * x, int K, bool multi_tok,
        float out_stock[16], float out_nano[16]) {
    const int sc_n = span / 128;
    const int sp_b = (span == 256) ? AIF25_V3_SPAN256_BYTES : AIF25_V3_SPAN128_BYTES;
    const int nch  = K / 128;

    std::vector<int8_t> xq;
    std::vector<float> xd, xs;
    host_inline_wht_q8(span, x, K, xq, xd, xs);

    // 1. Stock WARPS=3 exact FFMA 3-chain evaluation (k_aif25v3_decode_t1 vs aif25v3_moe_eval_imma8)
    for (int row = 0; row < 16; ++row) {
        if (!multi_tok) {
            float sum = 0.0f;
            for (int vw = 0; vw < 3; ++vw) {
                float q[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int c = vw; c < nch; c += 3) {
                    const int sp = c / sc_n, sub = c % sc_n;
                    const uint8_t * sp_ptr = slab + (size_t) sp * (size_t) sp_b;
                    uint16_t h_sc = 0;
                    std::memcpy(&h_sc, sp_ptr + row * 2, 2);
                    const float wsc = ggml_fp16_to_fp32(h_sc);
                    uint32_t rp[10];
                    std::memcpy(rp, sp_ptr + 32 + sub * 640 + row * 40, 40);
                    for (int t = 0; t < 4; ++t) {
                        const int dp = host_aif_eval_quarter(rp, xq.data() + c * 128 + t * 32, t);
                        const float bias = (t == 0) ? -AIF25_V3_IH3_BIAS : 0.0f;
                        const float term = std::fmaf(xs[c], bias, (float) dp * xd[c]);
                        q[t] = std::fmaf(wsc, term, q[t]);
                    }
                }
                sum += ((q[0] + q[1]) + q[2]) + q[3];
            }
            out_stock[row] = sum;
        } else {
            float tot = 0.0f;
            for (int vw = 0; vw < 3; ++vw) {
                float acc = 0.0f;
                for (int c = vw; c < nch; c += 3) {
                    const int sp = c / sc_n, sub = c % sc_n;
                    const uint8_t * sp_ptr = slab + (size_t) sp * (size_t) sp_b;
                    uint16_t h_sc = 0;
                    std::memcpy(&h_sc, sp_ptr + row * 2, 2);
                    const float wsc = ggml_fp16_to_fp32(h_sc);
                    uint32_t rp[10];
                    std::memcpy(rp, sp_ptr + 32 + sub * 640 + row * 40, 40);
                    int c_imma = 0;
                    for (int t = 0; t < 4; ++t) {
                        c_imma += host_aif_eval_quarter(rp, xq.data() + c * 128 + t * 32, t);
                    }
                    const float term = std::fmaf(xs[c], -AIF25_V3_IH3_BIAS, (float) c_imma * xd[c]);
                    acc = std::fmaf(wsc, term, acc);
                }
                tot += acc;
            }
            out_stock[row] = tot;
        }
    }

    // 2. NANO_MMID2 super-block (sb_step = nch <= 32 ? nch : 24) staged-term + coalesced-wsc FFMA 3-chain evaluation
    const int sb_step = (nch <= 32) ? nch : 24;
    for (int row = 0; row < 16; ++row) {
        if (!multi_tok) {
            float r_acc[3][4] = {};
            for (int ch_beg = 0; ch_beg < nch; ch_beg += sb_step) {
                const int sb_nch = std::min(sb_step, nch - ch_beg);
                const int sp_beg = ch_beg / sc_n;
                float u_ch[32][4] = {};
                float u_wsc[32]   = {};
                for (int lc = 0; lc < sb_nch; ++lc) {
                    const int c = ch_beg + lc;
                    const int sp = c / sc_n, sub = c % sc_n;
                    const uint8_t * sp_ptr = slab + (size_t) sp * (size_t) sp_b;
                    uint16_t h_sc = 0;
                    std::memcpy(&h_sc, sp_ptr + row * 2, 2);
                    u_wsc[sp - sp_beg] = ggml_fp16_to_fp32(h_sc);
                    uint32_t rp[10];
                    std::memcpy(rp, sp_ptr + 32 + sub * 640 + row * 40, 40);
                    for (int t = 0; t < 4; ++t) {
                        const int dp = host_aif_eval_quarter(rp, xq.data() + c * 128 + t * 32, t);
                        const float bias = (t == 0) ? -AIF25_V3_IH3_BIAS : 0.0f;
                        u_ch[lc][t] = std::fmaf(xs[c], bias, (float) dp * xd[c]);
                    }
                }
                for (int vw = 0; vw < 3; ++vw) {
                    for (int lc = vw; lc < sb_nch; lc += 3) {
                        const float wsc = u_wsc[lc / sc_n];
                        for (int t = 0; t < 4; ++t) {
                            r_acc[vw][t] = std::fmaf(wsc, u_ch[lc][t], r_acc[vw][t]);
                        }
                    }
                }
            }
            float tot = 0.0f;
            for (int vw = 0; vw < 3; ++vw) {
                tot += ((r_acc[vw][0] + r_acc[vw][1]) + r_acc[vw][2]) + r_acc[vw][3];
            }
            out_nano[row] = tot;
        } else {
            float r_acc[3] = { 0.0f, 0.0f, 0.0f };
            for (int ch_beg = 0; ch_beg < nch; ch_beg += sb_step) {
                const int sb_nch = std::min(sb_step, nch - ch_beg);
                const int sp_beg = ch_beg / sc_n;
                float u_ch[32]  = {};
                float u_wsc[32] = {};
                for (int lc = 0; lc < sb_nch; ++lc) {
                    const int c = ch_beg + lc;
                    const int sp = c / sc_n, sub = c % sc_n;
                    const uint8_t * sp_ptr = slab + (size_t) sp * (size_t) sp_b;
                    uint16_t h_sc = 0;
                    std::memcpy(&h_sc, sp_ptr + row * 2, 2);
                    u_wsc[sp - sp_beg] = ggml_fp16_to_fp32(h_sc);
                    uint32_t rp[10];
                    std::memcpy(rp, sp_ptr + 32 + sub * 640 + row * 40, 40);
                    int c_imma = 0;
                    for (int t = 0; t < 4; ++t) {
                        c_imma += host_aif_eval_quarter(rp, xq.data() + c * 128 + t * 32, t);
                    }
                    u_ch[lc] = std::fmaf(xs[c], -AIF25_V3_IH3_BIAS, (float) c_imma * xd[c]);
                }
                for (int vw = 0; vw < 3; ++vw) {
                    for (int lc = vw; lc < sb_nch; lc += 3) {
                        r_acc[vw] = std::fmaf(u_wsc[lc / sc_n], u_ch[lc], r_acc[vw]);
                    }
                }
            }
            out_nano[row] = ((0.0f + r_acc[0]) + r_acc[1]) + r_acc[2];
        }
    }
}

static int test_aif25_bit_exact_emulation() {
    // 5a. Verify inline WHT+Q8_1 matches ggml_aif25_v3_rotate_pack_x_q8_1 (within exact Q8_1 scale/sum)
    for (ggml_type wt : { GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128 }) {
        const int span = ggml_aif25_v3_span(wt);
        for (int K : { 512, 768, 1024, 2048, 4096, 6144 }) {
            std::vector<float> x((size_t) K);
            for (int i = 0; i < K; ++i) x[(size_t) i] = next_f32(-1.5f, 1.5f);

            std::vector<int8_t> xq_ref((size_t) K);
            std::vector<float> xd_ref((size_t) (K / 128)), xs_ref((size_t) (K / 128));
            CHECK(ggml_aif25_v3_rotate_pack_x_q8_1(wt, x.data(), K, xq_ref.data(), xd_ref.data(), xs_ref.data()),
                  "ggml_aif25_v3_rotate_pack_x_q8_1 failed");

            std::vector<int8_t> xq_got;
            std::vector<float> xd_got, xs_got;
            host_inline_wht_q8(span, x.data(), K, xq_got, xd_got, xs_got);

            for (int c = 0; c < K / 128; ++c) {
                CHECK(std::fabs(xd_got[(size_t) c] - xd_ref[(size_t) c]) <= 1e-6f * std::max(1.0f, std::fabs(xd_ref[(size_t) c])),
                      "WHT dx mismatch span=%d K=%d ch=%d got=%.9g ref=%.9g", span, K, c, xd_got[(size_t) c], xd_ref[(size_t) c]);
                CHECK(std::fabs(xs_got[(size_t) c] - xs_ref[(size_t) c]) <= 1e-4f * std::max(1.0f, std::fabs(xs_ref[(size_t) c])),
                      "WHT sx mismatch span=%d K=%d ch=%d got=%.9g ref=%.9g", span, K, c, xs_got[(size_t) c], xs_ref[(size_t) c]);
            }

            // 5b. Build random valid slab and verify 0-ULP bit-exact match vs stock WARPS=3 for N=1 and N=2..8
            const size_t sb_bytes = ggml_aif25_v3_slab_nbytes(wt, K);
            std::vector<uint8_t> slab(sb_bytes);
            const int sp_b = (span == 256) ? AIF25_V3_SPAN256_BYTES : AIF25_V3_SPAN128_BYTES;
            for (int sp = 0; sp < K / span; ++sp) {
                uint8_t * ptr = slab.data() + (size_t) sp * (size_t) sp_b;
                for (int r = 0; r < 16; ++r) {
                    const ggml_fp16_t h = ggml_fp32_to_fp16(next_f32(0.002f, 0.02f));
                    std::memcpy(ptr + r * 2, &h, 2);
                }
                for (size_t off = 32; off < (size_t) sp_b; off += 4) {
                    const uint32_t rw = (uint32_t) next_u64();
                    std::memcpy(ptr + off, &rw, 4);
                }
            }

            for (bool multi_tok : { false, true }) {
                float out_stock[16] = {}, out_nano[16] = {};
                host_aif25_slab_emulate(span, slab.data(), x.data(), K, multi_tok, out_stock, out_nano);
                for (int r = 0; r < 16; ++r) {
                    CHECK(bit_eq(out_stock[r], out_nano[r]),
                          "AIF25 0-ULP mismatch span=%d K=%d multi_tok=%d r=%d stock=%.9g nano=%.9g",
                          span, K, (int) multi_tok, r, out_stock[r], out_nano[r]);
                }
            }
        }
    }
    return 0;
}

// =================================================================================================
// 6. Real GGML CPU backend graph execution on routed UP/DOWN shapes (NMSE <= 5e-4 vs emulation)
// =================================================================================================
static int test_real_cpu_backend_graphs() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr, "failed to initialize GGML CPU backend");

    struct case_cfg {
        ggml_type wt;
        int64_t   K;
        int64_t   M;
        int       n_exp;
        int       n_ids;
        int       n_tok;
        bool      bcast_x;
    };
    const case_cfg cfgs[] = {
        { GGML_TYPE_MXFP4,    768, 4096, 16, 10, 1, true  },
        { GGML_TYPE_MXFP4,   4096,  768, 16, 10, 4, false },
        { GGML_TYPE_AIF25_V3, 768, 4096, 16, 10, 1, true  },
        { GGML_TYPE_AIF25_V3,4096,  768, 16, 10, 4, false },
    };

    for (const auto & c : cfgs) {
        ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        CHECK(ctx != nullptr, "ggml_init failed");

        ggml_tensor * as  = ggml_new_tensor_3d(ctx, c.wt, c.K, c.M, c.n_exp);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, c.bcast_x ? 1 : c.n_ids, c.n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_ids, c.n_tok);
        ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        CHECK(buf != nullptr, "ggml_backend_alloc_ctx_tensors failed");

        std::vector<int32_t> h_ids((size_t) c.n_ids * (size_t) c.n_tok);
        for (int tok = 0; tok < c.n_tok; ++tok) {
            for (int s = 0; s < c.n_ids; ++s) {
                // Include repeated expert 0 and skipped (-1) routes
                if (tok == 0 && s == 0) {
                    h_ids[(size_t) tok * (size_t) c.n_ids + (size_t) s] = -1;
                } else if (s < 3) {
                    h_ids[(size_t) tok * (size_t) c.n_ids + (size_t) s] = 0;
                } else {
                    h_ids[(size_t) tok * (size_t) c.n_ids + (size_t) s] = (tok * 5 + s) % c.n_exp;
                }
            }
        }
        ggml_backend_tensor_set(ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));

        std::vector<float> h_b((size_t) ggml_nelements(b));
        for (float & v : h_b) v = next_f32(-1.0f, 1.0f);
        ggml_backend_tensor_set(b, h_b.data(), 0, h_b.size() * sizeof(float));

        std::vector<uint8_t> h_w(ggml_nbytes(as));
        if (c.wt == GGML_TYPE_MXFP4) {
            const int64_t total_blks = (c.K / 32) * c.M * c.n_exp;
            for (int64_t bi = 0; bi < total_blks; ++bi) {
                uint8_t * bp = h_w.data() + (size_t) bi * 17;
                bp[0] = (uint8_t) (118 + (next_u64() % 11));
                const uint64_t r0 = next_u64(), r1 = next_u64();
                std::memcpy(bp + 1, &r0, 8);
                std::memcpy(bp + 9, &r1, 8);
            }
        } else {
            const size_t sp_b = AIF25_V3_SPAN256_BYTES;
            const size_t nblk = h_w.size() / sp_b;
            for (size_t bi = 0; bi < nblk; ++bi) {
                uint8_t * ptr = h_w.data() + bi * sp_b;
                for (int r = 0; r < 16; ++r) {
                    const ggml_fp16_t h = ggml_fp32_to_fp16(next_f32(0.002f, 0.02f));
                    std::memcpy(ptr + r * 2, &h, 2);
                }
                for (size_t off = 32; off < sp_b; off += 4) {
                    const uint32_t rw = (uint32_t) next_u64();
                    std::memcpy(ptr + off, &rw, 4);
                }
            }
        }
        ggml_backend_tensor_set(as, h_w.data(), 0, h_w.size());

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "CPU graph compute failed");

        std::vector<float> cpu_out((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, cpu_out.data(), 0, cpu_out.size() * sizeof(float));

        // Verify skipped route (tok=0, s=0) is exact 0.0f and compare active routes against our emulated kernel
        for (int64_t r = 0; r < c.M; ++r) {
            CHECK(bit_eq(cpu_out[(size_t) r], 0.0f), "CPU skipped route non-zero at r=%lld", (long long) r);
        }

        // Spot-check first 64 rows of two active routes against our pure-CPU emulated nano_mmid2 output
        std::vector<float> emu_vals, cpu_vals;
        const int check_rows = 64;
        const int check_routes[2] = { 1, c.n_ids * c.n_tok - 1 };
        for (int rt : check_routes) {
            const int s   = rt % c.n_ids;
            const int tok = rt / c.n_ids;
            const int32_t eid = h_ids[(size_t) rt];
            if (eid < 0) continue;
            const int ne11 = c.bcast_x ? 1 : c.n_ids;
            const float * x_row = h_b.data() + ((size_t) tok * (size_t) ne11 + (size_t) (s % ne11)) * (size_t) c.K;
            const float * y_cpu = cpu_out.data() + (size_t) rt * (size_t) c.M;
            if (c.wt == GGML_TYPE_MXFP4) {
                const size_t row_b = (size_t) (c.K / 32) * 17;
                const uint8_t * exp_ptr = h_w.data() + (size_t) eid * (size_t) c.M * row_b;
                for (int r = 0; r < check_rows; ++r) {
                    float ev = 0.0f;
                    host_nano_mxfp4_row(exp_ptr + (size_t) r * row_b, x_row, (int) c.K, c.n_tok > 1, ev);
                    emu_vals.push_back(ev);
                    cpu_vals.push_back(y_cpu[r]);
                }
            } else {
                const size_t slab_b = ggml_aif25_v3_slab_nbytes(c.wt, c.K);
                const uint8_t * exp_ptr = h_w.data() + (size_t) eid * (size_t) (c.M / 16) * slab_b;
                for (int sl = 0; sl < check_rows / 16; ++sl) {
                    float st[16] = {}, nm[16] = {};
                    host_aif25_slab_emulate(256, exp_ptr + (size_t) sl * slab_b, x_row, (int) c.K, c.n_tok > 1, st, nm);
                    for (int r = 0; r < 16; ++r) {
                        CHECK(bit_eq(st[r], nm[r]), "AIF25 real-shape stock vs nano 0-ULP mismatch");
                        emu_vals.push_back(nm[r]);
                        cpu_vals.push_back(y_cpu[sl * 16 + r]);
                    }
                }
            }
        }
        const double err = calc_nmse(emu_vals.data(), cpu_vals.data(), emu_vals.size());
        CHECK(std::isfinite(err) && err <= 5e-4,
              "Real CPU graph vs nano emulation NMSE=%.9g > 5e-4 (type=%s K=%lld M=%lld N=%d)",
              err, ggml_type_name(c.wt), (long long) c.K, (long long) c.M, c.n_tok);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_free(cpu);
    return 0;
}

} // namespace

int main() {
    if (test_mxfp4_decoder_exhaustive() != 0) return 1;
    if (test_mxfp4_extract_exhaustive() != 0) return 1;
    if (test_classifier_contract() != 0) return 1;
    if (test_classifier_real_ggml_tensors() != 0) return 1;
    if (test_mxfp4_bit_exact_emulation() != 0) return 1;
    if (test_aif25_bit_exact_emulation() != 0) return 1;
    if (test_real_cpu_backend_graphs() != 0) return 1;
    printf("test-nano-mmid2-cpu: PASS (%d checks)\n", g_checks);
    return 0;
}
