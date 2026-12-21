// Pure-CPU guard and host-mirror consistency harness for LLAMA_NANO_MMID_DOWN (large-K MXFP4 MUL_MAT_ID).
// Zero CUDA runtime dependency; verifies classifier guards, 6-PRMT E2M1 decoder, 17-byte strip
// extraction, warp-shuffle swizzled Q8_1 packing, and host-mirror 0-ULP consistency against the
// 1-warp-per-row stock mul_mat_vec_q_moe reduction order (n_tok=2..7). On GPU under -use_fast_math,
// e==0 subnormals flush to 0 identically in both stock and new kernels; real GPU identity is gated
// via test-backend-ops and test-mmid-mxfp4-down-cuda.

#include "ggml.h"
#include "mmid-mxfp4-down-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static uint64_t g_rng = 0x20261220DEADBEEFULL;

static uint64_t next_u64() {
    g_rng += 0x9e3779b97f4a7c15ULL;
    uint64_t z = g_rng;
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

// IEEE-754 float -> binary16 round-to-nearest-even (mirrors CUDA __float2half_rn)
static uint16_t host_f32_to_f16(float f) {
    return ggml_fp32_to_fp16(f);
}

static float host_f16_to_f32(uint16_t h) {
    return ggml_fp16_to_fp32(h);
}

static const int8_t k_mxfp4_lut[16] = {
     0,  1,  2,  3,  4,  6,  8, 12,
     0, -1, -2, -3, -4, -6, -8, -12,
};

// 1. Exhaustive 65,536-pattern test of 6-PRMT MXFP4 decoder
static int test_mxfp4_decoder_exhaustive() {
    for (uint32_t half = 0; half < 65536u; ++half) {
        const uint32_t q4 = half | ((half ^ 0xA55Au) << 16);
        uint32_t out_x = 0, out_y = 0;
        mmid_mxfp4_down_host_decode_interleaved(q4, out_x, out_y);
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte_in = (uint8_t) ((q4 >> (8 * b)) & 0xFFu);
            const int8_t exp_lo = k_mxfp4_lut[byte_in & 0x0Fu];
            const int8_t exp_hi = k_mxfp4_lut[byte_in >> 4];
            const uint32_t word = (b < 2) ? out_x : out_y;
            const int shift = (b & 1) * 16;
            const int8_t got_lo = (int8_t) ((word >> (shift + 0)) & 0xFFu);
            const int8_t got_hi = (int8_t) ((word >> (shift + 8)) & 0xFFu);
            CHECK(got_lo == exp_lo && got_hi == exp_hi,
                  "decoder mismatch q4=0x%08x b=%d got=(%d,%d) exp=(%d,%d)",
                  q4, b, (int) got_lo, (int) got_hi, (int) exp_lo, (int) exp_hi);
        }
    }
    return 0;
}

// 2. Strip extraction bounds & exactness for cblks in {16, 32} (0 OOB words)
static int test_mxfp4_strip_extract() {
    for (int cblks : {16, 32}) {
        const int nbytes = cblks * MMID_MXFP4_DOWN_BLK_BYTES;
        const int nwords = nbytes / 4;
        CHECK(nbytes % 16 == 0, "strip nbytes=%d not 16B-aligned", nbytes);
        std::vector<uint8_t> raw((size_t) nbytes);
        for (int i = 0; i < nbytes; ++i) {
            raw[i] = (uint8_t) (next_u64() & 0xFFu);
        }
        std::vector<uint32_t> words((size_t) nwords);
        std::memcpy(words.data(), raw.data(), (size_t) nbytes);

        for (int blk = 0; blk < cblks; ++blk) {
            for (int h = 0; h < 2; ++h) {
                const int off_q = blk * 17 + 1 + 8 * h;
                CHECK((off_q >> 2) + 1 < nwords && ((off_q + 7) >> 2) < nwords,
                      "OOB word access cblks=%d blk=%d h=%d", cblks, blk, h);
                uint8_t e = 0; uint32_t q0 = 0, q1 = 0;
                mmid_mxfp4_down_host_extract_half(words.data(), blk, h, e, q0, q1);
                CHECK(e == raw[(size_t) blk * 17], "e mismatch blk=%d", blk);
                uint32_t exp0 = 0, exp1 = 0;
                std::memcpy(&exp0, raw.data() + off_q + 0, 4);
                std::memcpy(&exp1, raw.data() + off_q + 4, 4);
                CHECK(q0 == exp0 && q1 == exp1,
                      "q mismatch cblks=%d blk=%d h=%d got=(0x%08x,0x%08x) exp=(0x%08x,0x%08x)",
                      cblks, blk, h, q0, q1, exp0, exp1);
            }
        }
    }
    return 0;
}

// 3. Warp-shuffle swizzled Q8_1 byte packing exactness
static int test_swizzled_q8_pack() {
    int8_t q[32];
    for (int i = 0; i < 32; ++i) {
        q[i] = (int8_t) ((int) (next_u64() % 255u) - 127);
    }
    uint32_t words[8] = {};
    uint32_t pair[32];
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t q_u8 = (uint32_t) (uint8_t) q[lane];
        const uint32_t q_hi = (uint32_t) (uint8_t) q[lane ^ 16];
        pair[lane] = q_u8 | (q_hi << 8);
    }
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t p_next = (lane + 1 < 32) ? pair[lane + 1] : pair[lane];
        const uint32_t word = pair[lane] | (p_next << 16);
        if ((lane & 17) == 0) {
            words[lane >> 1] = word;
        }
    }
    int8_t packed[32];
    std::memcpy(packed, words, 32);
    for (int j = 0; j < 32; ++j) {
        const int sw = mmid_mxfp4_down_q8_swizzle_idx(j);
        CHECK(packed[sw] == q[j], "swizzle mismatch j=%d sw=%d got=%d exp=%d",
              j, sw, (int) packed[sw], (int) q[j]);
    }
    return 0;
}

// 4. Classifier guard matrix
static mmid_mxfp4_down_desc make_valid_desc(int64_t M = 768, int64_t K = 4096, int64_t n_exp = 512,
                                            int64_t n_ids = 10, int64_t n_tok = 3, int64_t ne11 = 10) {
    mmid_mxfp4_down_desc d = {};
    const size_t row_bytes = (size_t) (K / 32) * 17u;
    d.wtype  = GGML_TYPE_MXFP4;
    d.xtype  = GGML_TYPE_F32;
    d.ytype  = GGML_TYPE_F32;
    d.itype  = GGML_TYPE_I32;
    d.K      = K;
    d.M      = M;
    d.n_exp  = n_exp;
    d.ne03   = 1;
    d.ne10   = K;
    d.ne11   = ne11;
    d.ne12   = n_tok;
    d.ne13   = 1;
    d.n_ids  = n_ids;
    d.n_tok  = n_tok;
    d.ne0    = M;
    d.ne1    = n_ids;
    d.ne2    = n_tok;
    d.ne3    = 1;
    d.w_nb0  = 17u;
    d.w_nb1  = row_bytes;
    d.w_nb2  = row_bytes * (size_t) M;
    d.w_nb3  = d.w_nb2 * (size_t) n_exp;
    d.x_nb0  = sizeof(float);
    d.x_nb1  = sizeof(float) * (size_t) K;
    d.x_nb2  = d.x_nb1 * (size_t) ne11;
    d.y_nb0  = sizeof(float);
    d.y_nb1  = sizeof(float) * (size_t) M;
    d.y_nb2  = d.y_nb1 * (size_t) n_ids;
    d.i_nb0  = sizeof(int32_t);
    d.i_nb1  = sizeof(int32_t) * (size_t) n_ids;
    d.w_addr = 0x10000000ULL;
    d.x_addr = 0x20000000ULL;
    d.y_addr = 0x30000000ULL;
    d.i_addr = 0x40000000ULL;
    return d;
}

static int test_classifier_guards() {
    const mmid_mxfp4_down_policy pol_on    = { true,  8, false };
    const mmid_mxfp4_down_policy pol_bcast = { true,  8, true  };
    const mmid_mxfp4_down_policy pol_off   = { false, 8, false };

    // Valid target shapes (true DOWN: ne11 == n_ids)
    for (int nt : {1, 2, 3, 4, 6, 8}) {
        auto d = make_valid_desc(768, 4096, 512, 10, nt, 10);
        CHECK(mmid_mxfp4_down_supported(d, pol_on, true), "valid n_tok=%d rejected", nt);
        CHECK(!mmid_mxfp4_down_supported(d, pol_off, true), "disabled policy accepted");
    }
    // Valid K=2048, 2560 (nb%32==16), 3072, odd M=767, M=1, padded strides; ne11=1 gated by allow_bcast_x
    CHECK(mmid_mxfp4_down_supported(make_valid_desc(768, 2048, 512, 10, 2, 10), pol_on, true), "K=2048 rejected");
    CHECK(mmid_mxfp4_down_supported(make_valid_desc(768, 2560, 512, 10, 3, 10), pol_on, true), "K=2560 rejected");
    CHECK(mmid_mxfp4_down_supported(make_valid_desc(768, 3072, 512, 10, 4, 10), pol_on, true), "K=3072 rejected");
    CHECK(mmid_mxfp4_down_supported(make_valid_desc(767, 4096, 512, 10, 3, 10), pol_on, true), "odd M=767 rejected");
    CHECK(mmid_mxfp4_down_supported(make_valid_desc(1,   4096, 512, 10, 1, 10), pol_on, true), "M=1 rejected");
    CHECK(!mmid_mxfp4_down_supported(make_valid_desc(768, 4096, 512, 10, 3, 1), pol_on, true), "ne11=1 must reject when allow_bcast_x=false");
    CHECK(mmid_mxfp4_down_supported(make_valid_desc(768, 4096, 512, 10, 3, 1), pol_bcast, true), "ne11=1 rejected with allow_bcast_x=true");
    {
        auto d = make_valid_desc(768, 4096, 512, 10, 3, 10);
        d.x_nb1 += 64; d.x_nb2 = d.x_nb1 * 10 + 128;
        d.y_nb1 += 32; d.y_nb2 = d.y_nb1 * 10 + 64;
        d.i_nb1 += 16;
        d.w_nb2 += 16; d.w_nb3 = d.w_nb2 * 512;
        CHECK(mmid_mxfp4_down_supported(d, pol_on, true), "padded aligned strides rejected");
    }

    // Rejections
    CHECK(!mmid_mxfp4_down_supported(make_valid_desc(4096, 768, 512, 10, 2, 1), pol_bcast, true), "small-K (K=768, ne11=1) must reject");
    CHECK(!mmid_mxfp4_down_supported(make_valid_desc(768, 1536, 512, 10, 2, 10), pol_on, true), "K=1536 must reject");
    CHECK(!mmid_mxfp4_down_supported(make_valid_desc(768, 4128, 512, 10, 2, 10), pol_on, true), "unaligned K=4128 must reject");
    CHECK(!mmid_mxfp4_down_supported(make_valid_desc(768, 4096, 512, 10, 9, 10), pol_on, true), "n_tok=9 must reject");
    {
        const mmid_mxfp4_down_policy pol7 = { true, 7, false };
        CHECK(!mmid_mxfp4_down_supported(make_valid_desc(768, 4096, 512, 10, 8, 10), pol7, true), "max_tok=7 must reject n_tok=8");
    }
    {
        auto d = make_valid_desc(); d.wtype = GGML_TYPE_Q4_K;
        CHECK(!mmid_mxfp4_down_supported(d, pol_on, true), "non-MXFP4 must reject");
    }
    {
        auto d = make_valid_desc(); d.w_is_host = true;
        CHECK(!mmid_mxfp4_down_supported(d, pol_on, true), "host weight must reject");
    }
    {
        auto d = make_valid_desc(); d.has_extra_src = true;
        CHECK(!mmid_mxfp4_down_supported(d, pol_on, true), "extra src must reject");
    }
    {
        auto d = make_valid_desc(); d.w_addr += 4;
        CHECK(!mmid_mxfp4_down_supported(d, pol_on, true), "unaligned w_addr must reject");
    }
    {
        auto d = make_valid_desc(); d.w_nb2 += 4; d.w_nb3 = d.w_nb2 * 512;
        CHECK(!mmid_mxfp4_down_supported(d, pol_on, true), "unaligned w_nb2 must reject");
    }
    {
        auto d = make_valid_desc(); d.x_addr += 2;
        CHECK(!mmid_mxfp4_down_supported(d, pol_on, true), "unaligned x_addr must reject");
    }
    {
        auto d = make_valid_desc(768, 4096, 512, 20, 7, 20); // 140 > 128 routes
        CHECK(!mmid_mxfp4_down_supported(d, pol_on, true), "n_routes>128 must reject");
    }

    // Default-ON, =0 kill switch, and LLAMA_DEFAULTS=legacy opt-out checks
    CHECK(mmid_mxfp4_down_env_enabled_str(nullptr, nullptr), "LLAMA_NANO_MMID_DOWN must default ON");
    CHECK(mmid_mxfp4_down_env_enabled_str("",      nullptr), "empty LLAMA_NANO_MMID_DOWN must default ON");
    CHECK(!mmid_mxfp4_down_env_enabled_str("0",    nullptr), "LLAMA_NANO_MMID_DOWN=0 must disable");
    CHECK(mmid_mxfp4_down_env_enabled_str("1",     nullptr), "LLAMA_NANO_MMID_DOWN=1 must enable");
    CHECK(!mmid_mxfp4_down_env_enabled_str(nullptr, "legacy"), "LLAMA_DEFAULTS=legacy must disable LLAMA_NANO_MMID_DOWN");
    CHECK(!mmid_mxfp4_down_env_enabled_str("",      "LEGACY"), "LLAMA_DEFAULTS=LEGACY must disable LLAMA_NANO_MMID_DOWN");
    CHECK(mmid_mxfp4_down_env_enabled_str("1",      "legacy"), "explicit LLAMA_NANO_MMID_DOWN=1 must override legacy");
    return 0;
}

// 5. Full host emulation of Launch 1 + Launch 2 vs reference vec_dot_mxfp4_q8_1 (0-ULP bit-exact!)
static int run_emulation_case(
        const char * label, int M, int K, int n_exp, int n_ids, int n_tok, int ne11,
        int ids_stride, int x_pad, int y_pad, const std::vector<int32_t> & ids_in, bool inject_edge_vals) {
    const int nb = K / 32;
    const int row_bytes = nb * 17;
    const size_t exp_bytes = (size_t) M * (size_t) row_bytes;
    const int n_routes = n_ids * n_tok;
    const int n_xvecs = (ne11 == 1) ? n_tok : n_routes;
    const int x_s1 = K + x_pad;
    const int x_s2 = x_s1 * ne11;
    const int y_s1 = M + y_pad;
    const int y_s2 = y_s1 * n_ids;

    std::vector<uint8_t> W((size_t) n_exp * exp_bytes);
    for (size_t i = 0; i < W.size(); ++i) {
        W[i] = (uint8_t) (next_u64() & 0xFFu);
    }
    // Keep E8M0 exponents in a safe non-overflowing range [120..132] plus explicit e=0 edge blocks
    for (int e = 0; e < n_exp; ++e) {
        for (int r = 0; r < M; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t exp_byte = (uint8_t) (120 + (next_u64() % 13u));
                if (inject_edge_vals && b == 0 && (r % 7 == 0)) {
                    exp_byte = 0; // subnormal E8M0 edge case
                }
                W[(size_t) e * exp_bytes + (size_t) r * row_bytes + (size_t) b * 17] = exp_byte;
            }
        }
    }

    std::vector<float> X((size_t) n_tok * x_s2, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < ne11; ++c) {
            float * xp = X.data() + (size_t) t * x_s2 + (size_t) c * x_s1;
            for (int k = 0; k < K; ++k) {
                xp[k] = next_f32(-2.0f, 2.0f);
            }
            if (inject_edge_vals && nb >= 4) {
                // All-zero block (amax == 0)
                std::fill(xp + 32, xp + 64, 0.0f);
            }
        }
    }

    // --- Reference: stock quantize_q8_1 + mul_mat_vec_q_moe (1-warp/row, VDR=2, kbx=lane/2 + 16*iter) ---
    std::vector<float> Y_ref((size_t) n_tok * y_s2, 12345.0f); // sentinel to prove skipped slots overwrite with 0
    for (int t = 0; t < n_tok; ++t) {
        for (int s = 0; s < n_ids; ++s) {
            const int32_t eid = ids_in[(size_t) t * ids_stride + s];
            float * yp = Y_ref.data() + (size_t) t * y_s2 + (size_t) s * y_s1;
            if (eid < 0 || eid >= n_exp) {
                std::fill(yp, yp + M, 0.0f);
                continue;
            }
            const float * xp = X.data() + (size_t) t * x_s2 + (size_t) (s % ne11) * x_s1;
            // Stock unswizzled q8_1
            std::vector<int8_t> q8_ref((size_t) K);
            std::vector<uint16_t> d8_ref((size_t) nb);
            for (int b = 0; b < nb; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(xp[b * 32 + j]));
                }
                const float d = amax / 127.0f;
                d8_ref[b] = host_f32_to_f16(d);
                for (int j = 0; j < 32; ++j) {
                    q8_ref[b * 32 + j] = (amax == 0.0f) ? (int8_t) 0 : (int8_t) std::round(xp[b * 32 + j] / d);
                }
            }
            const uint8_t * wp = W.data() + (size_t) eid * exp_bytes;
            for (int r = 0; r < M; ++r) {
                const uint8_t * wr = wp + (size_t) r * row_bytes;
                float lane_acc[32] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    const int iqs = 2 * (lane & 1);
                    float acc = 0.0f;
                    for (int kbx = lane >> 1; kbx < nb; kbx += 16) {
                        const uint8_t * blk = wr + kbx * 17;
                        const uint8_t e = blk[0];
                        int sumi = 0;
                        for (int l = 0; l < 2; ++l) {
                            int32_t q4 = 0;
                            std::memcpy(&q4, blk + 1 + 4 * (iqs + l), 4);
                            int32_t q8_lo = 0, q8_hi = 0;
                            std::memcpy(&q8_lo, q8_ref.data() + kbx * 32 + 4 * (iqs + l + 0), 4);
                            std::memcpy(&q8_hi, q8_ref.data() + kbx * 32 + 4 * (iqs + l + 4), 4);
                            uint32_t vx = 0, vy = 0;
                            for (int bi = 0; bi < 4; ++bi) {
                                const uint8_t u = (uint8_t) ((q4 >> (8 * bi)) & 0xFFu);
                                vx |= ((uint32_t) (uint8_t) k_mxfp4_lut[u & 0x0Fu]) << (8 * bi);
                                vy |= ((uint32_t) (uint8_t) k_mxfp4_lut[u >> 4])    << (8 * bi);
                            }
                            sumi = host_dp4a((int) vx, q8_lo, sumi);
                            sumi = host_dp4a((int) vy, q8_hi, sumi);
                        }
                        const float d = (host_e8m0_to_fp32(e) * 0.5f) * host_f16_to_f32(d8_ref[kbx]);
                        acc = std::fmaf(d, (float) sumi, acc);
                    }
                    lane_acc[lane] = acc;
                }
                yp[r] = host_warp_reduce_sum_32(lane_acc);
            }
        }
    }

    // --- Emulate Launch 1 (active-only swizzled SoA Q8_1) ---
    std::vector<int8_t>   q8_qs((size_t) n_xvecs * nb * 32, (int8_t) 0x5A); // sentinel proves skipped routes never read
    std::vector<uint16_t> q8_d((size_t) n_xvecs * nb, 0x7FFF);
    for (int xvec = 0; xvec < n_xvecs; ++xvec) {
        const float * xp = nullptr;
        if (ne11 == 1) {
            xp = X.data() + (size_t) xvec * x_s2;
        } else {
            const int rs = xvec % n_ids;
            const int rt = xvec / n_ids;
            const int32_t eid = ids_in[(size_t) rt * ids_stride + rs];
            if (eid < 0 || eid >= n_exp) {
                continue;
            }
            xp = X.data() + (size_t) rt * x_s2 + (size_t) rs * x_s1;
        }
        for (int blk = 0; blk < nb; ++blk) {
            float amax = 0.0f;
            for (int lane = 0; lane < 32; ++lane) {
                amax = std::max(amax, std::fabs(xp[blk * 32 + lane]));
            }
            const float d = amax / 127.0f;
            q8_d[(size_t) xvec * nb + blk] = host_f32_to_f16(d);
            int8_t * dst_q = q8_qs.data() + ((size_t) xvec * nb + blk) * 32;
            for (int lane = 0; lane < 32; ++lane) {
                const int8_t q = (amax == 0.0f) ? (int8_t) 0 : (int8_t) std::round(xp[blk * 32 + lane] / d);
                dst_q[mmid_mxfp4_down_q8_swizzle_idx(lane)] = q;
            }
        }
    }

    // --- Emulate Launch 2 (deduplicated double-buffered strip GEMV) ---
    std::vector<float> Y_got((size_t) n_tok * y_s2, 12345.0f);
    const int max_fc = (n_tok == 1) ? 1 : (n_tok == 2 ? 2 : (n_tok == 3 ? 3 : 4));
    for (int r0 = 0; r0 < n_routes; ++r0) {
        const int s0 = r0 % n_ids;
        const int t0 = r0 / n_ids;
        const int32_t eid = ids_in[(size_t) t0 * ids_stride + s0];
        if (eid < 0 || eid >= n_exp) {
            float * yp = Y_got.data() + (size_t) t0 * y_s2 + (size_t) s0 * y_s1;
            std::fill(yp, yp + M, 0.0f);
            continue;
        }
        bool is_leader = true;
        for (int j = 0; j < r0; ++j) {
            if (ids_in[(size_t) (j / n_ids) * ids_stride + (j % n_ids)] == eid) {
                is_leader = false;
                break;
            }
        }
        if (!is_leader) {
            continue;
        }
        std::vector<int> routes;
        for (int j = r0; j < n_routes; ++j) {
            if (ids_in[(size_t) (j / n_ids) * ids_stride + (j % n_ids)] == eid) {
                routes.push_back(j);
            }
        }
        const uint8_t * wp = W.data() + (size_t) eid * exp_bytes;
        for (int r = 0; r < M; ++r) {
            const uint8_t * wr = wp + (size_t) r * row_bytes;
            for (int done = 0; done < (int) routes.size(); done += max_fc) {
                const int nc = std::min(max_fc, (int) routes.size() - done);
                std::vector<std::vector<float>> acc((size_t) nc, std::vector<float>(32, 0.0f));
                for (int k0 = 0; k0 < nb; k0 += 32) {
                    const int cblks = std::min(32, nb - k0);
                    const int cbytes = cblks * 17;
                    std::vector<uint32_t> sb((size_t) cbytes / 4);
                    std::memcpy(sb.data(), wr + (size_t) k0 * 17, (size_t) cbytes);
                    for (int sub = 0; sub < (cblks > 16 ? 2 : 1); ++sub) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int local_blk = sub * 16 + (lane >> 1);
                            const int half_idx  = lane & 1;
                            const int g_blk     = k0 + local_blk;
                            uint8_t e = 0; uint32_t q0 = 0, q1 = 0;
                            mmid_mxfp4_down_host_extract_half(sb.data(), local_blk, half_idx, e, q0, q1);
                            uint32_t v0x, v0y, v1x, v1y;
                            mmid_mxfp4_down_host_decode_interleaved(q0, v0x, v0y);
                            mmid_mxfp4_down_host_decode_interleaved(q1, v1x, v1y);
                            const float de = host_e8m0_to_fp32(e) * 0.5f;
                            for (int j = 0; j < nc; ++j) {
                                const int rt = routes[(size_t) (done + j)];
                                const int xvec = (ne11 == 1) ? (rt / n_ids) : rt;
                                const int8_t * xq = q8_qs.data() + ((size_t) xvec * nb + g_blk) * 32 + half_idx * 16;
                                int32_t x4[4];
                                std::memcpy(x4, xq, 16);
                                int sumi = host_dp4a((int) v0x, x4[0], 0);
                                sumi     = host_dp4a((int) v0y, x4[1], sumi);
                                sumi     = host_dp4a((int) v1x, x4[2], sumi);
                                sumi     = host_dp4a((int) v1y, x4[3], sumi);
                                const float xd = host_f16_to_f32(q8_d[(size_t) xvec * nb + g_blk]);
                                acc[j][lane] = std::fmaf(de * xd, (float) sumi, acc[j][lane]);
                            }
                        }
                    }
                }
                for (int j = 0; j < nc; ++j) {
                    const int rt = routes[(size_t) (done + j)];
                    const int rs = rt % n_ids;
                    const int rtok = rt / n_ids;
                    Y_got[(size_t) rtok * y_s2 + (size_t) rs * y_s1 + r] = host_warp_reduce_sum_32(acc[j].data());
                }
            }
        }
    }

    // Verify 0-ULP bit-for-bit equality across all outputs
    for (int t = 0; t < n_tok; ++t) {
        for (int s = 0; s < n_ids; ++s) {
            for (int r = 0; r < M; ++r) {
                const float ref = Y_ref[(size_t) t * y_s2 + (size_t) s * y_s1 + r];
                const float got = Y_got[(size_t) t * y_s2 + (size_t) s * y_s1 + r];
                CHECK(bit_eq(ref, got),
                      "%s mismatch at t=%d s=%d r=%d: got=%.9g ref=%.9g",
                      label, t, s, r, got, ref);
            }
        }
    }
    return 0;
}

static int test_emulation_suite() {
    // Small M for fast CPU runtime while keeping full K=4096 / K=2560 and real n_ids=10, n_tok=1..8
    // 1. Standard n_tok=1,2,3,4,6,8 with mixed unique + duplicate + skipped routes
    for (int nt : {1, 2, 3, 4, 6, 8}) {
        const int n_ids = 10, n_exp = 16;
        std::vector<int32_t> ids((size_t) nt * n_ids);
        for (int i = 0; i < nt * n_ids; ++i) {
            const uint64_t r = next_u64() % 20u;
            if (r == 0)      ids[i] = -1;       // skipped
            else if (r == 1) ids[i] = n_exp;    // OOB
            else             ids[i] = (int32_t) (r % 8u); // heavy dupes (>4 dupes for nt>=4!)
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "K4096_nt%d_dupes_skip", nt);
        if (run_emulation_case(lbl, 19, 4096, n_exp, n_ids, nt, n_ids, n_ids, 0, 0, ids, true)) {
            return 1;
        }
    }
    // 2. Duplicate expert within single token (n_tok=1)
    {
        std::vector<int32_t> ids = {3, 3, -1, 3, 7, 3, 3, 16, 0, 3}; // 6x expert 3 + 2 invalid
        if (run_emulation_case("same_tok_dupes", 17, 4096, 16, 10, 1, 10, 10, 0, 0, ids, false)) {
            return 1;
        }
    }
    // 3. All-skipped routes
    {
        std::vector<int32_t> ids(30, -1);
        ids[5] = 999;
        if (run_emulation_case("all_skipped", 15, 4096, 16, 10, 3, 10, 10, 0, 0, ids, false)) {
            return 1;
        }
    }
    // 4. Tail 16-block strip (K=2560, nb=80) + odd M=11 + strided ids/X/Y + ne11=1
    {
        const int n_ids = 10, n_tok = 4, ids_stride = 14;
        std::vector<int32_t> ids((size_t) n_tok * ids_stride, -777);
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_ids; ++s) {
                ids[(size_t) t * ids_stride + s] = (s == 9) ? -1 : (int32_t) ((t + s) % 5);
            }
        }
        if (run_emulation_case("K2560_oddM_strided_ne11_1", 11, 2560, 8, n_ids, n_tok, 1, ids_stride, 16, 5, ids, true)) {
            return 1;
        }
    }
    // 5. Production Nano dimensions spot-check (M=768, K=4096, n_ids=10, n_tok=3, n_exp=32)
    {
        const int n_ids = 10, n_tok = 3;
        std::vector<int32_t> ids((size_t) n_tok * n_ids);
        for (int i = 0; i < n_tok * n_ids; ++i) {
            ids[i] = (i % 7 == 0) ? -1 : (int32_t) (next_u64() % 12u);
        }
        if (run_emulation_case("nano_M768_K4096_nt3", 768, 4096, 32, n_ids, n_tok, n_ids, n_ids, 0, 0, ids, false)) {
            return 1;
        }
    }
    return 0;
}

} // namespace

int main() {
    if (test_mxfp4_decoder_exhaustive()) return 1;
    if (test_mxfp4_strip_extract())      return 1;
    if (test_swizzled_q8_pack())         return 1;
    if (test_classifier_guards())        return 1;
    if (test_emulation_suite())          return 1;
    printf("test-mmid-mxfp4-down-cpu: ALL PASS (%d checks)\n", g_checks);
    return 0;
}
