#include "amp_train.h"
#include "amp_train_internal.h"

#include "ggml.h"
#include "ggml-ai4-decode.h"
#include "ggml-ai4.h"
#include "ggml-ai8h.h"
#include "ggml-aif175.h"
#include "ggml-aif25.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ait.h"
#include "ggml-common.h"
#include "ggml-quants.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#  include <unistd.h>
#endif

namespace {

// Scratch files live in the platform temp directory (there is no /tmp on Windows).
static std::string tmp_path(const char * name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

int g_failures = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
        return; \
    } \
} while (0)

uint16_t make_valid_fp16(std::mt19937 & rng, bool allow_zero) {
    if (allow_zero && (rng() % 7 == 0)) {
        return 0x0000u; // canonical positive zero
    }
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    float v = dist(rng);
    if (std::fabs(v) < 1e-3f) v = 0.05f;
    return amp_train::f32_to_f16_rn(v);
}

// Fill a syntactically valid payload for any AI+ format (finite non-NaN FP16 scales + random bitstreams).
std::vector<uint8_t> make_valid_ai_payload(ggml_type t, int64_t K, int64_t M, int64_t E, uint32_t seed) {
    std::mt19937 rng(seed);
    const uint64_t slice_b = amp_type_slice_nbytes((int32_t) t, K, M);
    std::vector<uint8_t> buf((size_t) slice_b * (size_t) E);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = (uint8_t) (rng() & 0xFFu);
    }

    const int64_t n_slabs = M / 16;
    const size_t sb = (size_t) (slice_b / (uint64_t) n_slabs);

    for (int64_t e = 0; e < E; ++e) {
        uint8_t * sbase = buf.data() + (size_t) e * (size_t) slice_b;
        if (ggml_ait_rate(t) != 0) {
            const int k = ggml_ait_rate(t);
            const int64_t S = K / AIT_KS;
            const int64_t n_rt = M / AIT_TR;
            const size_t cb = (size_t) AIT_CHUNK_BYTES(k);
            const size_t tb = (size_t) AIT_TRELLIS_BYTES(k);
            for (int64_t rt = 0; rt < n_rt; ++rt) {
                for (int64_t ks = 0; ks < S; ++ks) {
                    uint8_t * chk = sbase + (size_t) (rt * S + ks) * cb;
                    for (int i = 0; i < 16; ++i) {
                        const uint16_t rs = make_valid_fp16(rng, true);
                        const uint16_t cs = make_valid_fp16(rng, false);
                        std::memcpy(chk + tb + 2 * i, &rs, 2);
                        std::memcpy(chk + tb + 32 + 2 * i, &cs, 2);
                    }
                }
            }
        } else if (t == GGML_TYPE_AI65NL) {
            const int64_t nk = K / 128;
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * slab = sbase + (size_t) g * sb;
                for (int64_t u = 0; u < nk; ++u) {
                    uint8_t * unit = slab + (size_t) u * 1696u;
                    const size_t d_off = ((u & 1) == 0) ? 1664u : 0u;
                    for (int r = 0; r < 16; ++r) {
                        const uint16_t d = make_valid_fp16(rng, true);
                        std::memcpy(unit + d_off + 2 * r, &d, 2);
                    }
                }
            }
        } else if (t == GGML_TYPE_AI8H) {
            const int64_t nu = K / 128;
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * slab = sbase + (size_t) g * sb;
                for (int64_t u = 0; u < nu; ++u) {
                    uint8_t * unit = slab + (size_t) u * 2112u;
                    for (int r = 0; r < 16; ++r) {
                        const uint16_t d = make_valid_fp16(rng, true);
                        const uint32_t ds = (uint32_t) d | ((rng() & 0xFFFFu) << 16);
                        std::memcpy(unit + 4 * r, &ds, 4);
                    }
                    // Clamp q bytes out of -128 per AI8H spec.
                    for (size_t q = 64; q < 2112; ++q) {
                        if ((int8_t) unit[q] == -128) unit[q] = (uint8_t) -127;
                    }
                }
            }
        } else if (t == GGML_TYPE_AIF25_V3 || t == GGML_TYPE_AIF25_V3_128) {
            const int span = (t == GGML_TYPE_AIF25_V3) ? 256 : 128;
            const size_t blk_b = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
            const int64_t nsp = K / span;
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * slab = sbase + (size_t) g * sb;
                for (int64_t sp = 0; sp < nsp; ++sp) {
                    uint8_t * blk = slab + (size_t) sp * blk_b;
                    for (int r = 0; r < 16; ++r) {
                        const uint16_t d = make_valid_fp16(rng, true);
                        std::memcpy(blk + 2 * r, &d, 2);
                    }
                }
            }
        } else if (t == GGML_TYPE_AIF35_V3 || t == GGML_TYPE_AIF35_V3_128) {
            const int span = (t == GGML_TYPE_AIF35_V3) ? 256 : 128;
            const size_t blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
            const int64_t nsp = K / span;
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * slab = sbase + (size_t) g * sb;
                for (int64_t sp = 0; sp < nsp; ++sp) {
                    uint8_t * blk = slab + (size_t) sp * blk_b;
                    for (int r = 0; r < 16; ++r) {
                        const uint16_t d = make_valid_fp16(rng, true);
                        std::memcpy(blk + 2 * r, &d, 2);
                    }
                }
            }
        } else if (t == GGML_TYPE_AIF175_U2) {
            const int64_t nb = K / 512;
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * slab = sbase + (size_t) g * sb;
                for (int64_t b = 0; b < nb; ++b) {
                    uint8_t * blk = slab + (size_t) b * AIF175_BLOCK_BYTES;
                    for (int r = 0; r < 16; ++r) {
                        const uint16_t d = make_valid_fp16(rng, true);
                        std::memcpy(blk + 2 * r, &d, 2);
                    }
                }
            }
        } else if (t == GGML_TYPE_AIF25_U || t == GGML_TYPE_AIF25_U2 || t == GGML_TYPE_AIF25_U2_512) {
            const int cps = (t == GGML_TYPE_AIF25_U) ? 1 : (t == GGML_TYPE_AIF25_U2_512) ? 4 : 5;
            const size_t blk_b = (size_t) (32 + cps * 640);
            const int64_t nb = K / (128 * cps);
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * slab = sbase + (size_t) g * sb;
                for (int64_t b = 0; b < nb; ++b) {
                    uint8_t * blk = slab + (size_t) b * blk_b;
                    for (int r = 0; r < 16; ++r) {
                        const uint16_t d = make_valid_fp16(rng, true);
                        std::memcpy(blk + 2 * r, &d, 2);
                    }
                }
            }
        } else if (ggml_ai4v2_rate(t) != 0) {
            const int k = ggml_ai4_rate(t);
            const int units = ggml_ai4v2_chunks(t);
            const size_t blk_b = (size_t) AI4V2_BLOCK_BYTES_N(k, units);
            const int64_t nb = K / ((int64_t) units * AI4U_UK);
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * slab = sbase + (size_t) g * sb;
                for (int64_t b = 0; b < nb; ++b) {
                    uint8_t * blk = slab + (size_t) b * blk_b;
                    for (int r = 0; r < 16; ++r) {
                        const uint16_t d = make_valid_fp16(rng, true);
                        std::memcpy(blk + 2 * r, &d, 2);
                    }
                }
            }
        } else {
            const int k = ggml_ai4_rate(t);
            const size_t ub = (size_t) AI4U_UNIT_BYTES(k);
            const int64_t nu = K / AI4U_UK;
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * slab = sbase + (size_t) g * sb;
                for (int64_t u = 0; u < nu; ++u) {
                    uint8_t * blk = slab + (size_t) u * ub;
                    for (int r = 0; r < 16; ++r) {
                        const uint16_t d = make_valid_fp16(rng, true);
                        std::memcpy(blk + 2 * r, &d, 2);
                    }
                }
            }
        }
    }
    return buf;
}

std::vector<uint8_t> make_valid_std_payload(ggml_type t, int64_t K, int64_t M, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> src((size_t) M * (size_t) K);
    for (float & v : src) v = dist(rng);

    const uint64_t nb = amp_type_slice_nbytes((int32_t) t, K, M);
    std::vector<uint8_t> dst((size_t) nb);
    if (t == GGML_TYPE_F32) {
        std::memcpy(dst.data(), src.data(), dst.size());
    } else {
        const size_t written = ggml_quantize_chunk(t, src.data(), dst.data(), 0, M, K, nullptr);
        if (written != dst.size()) {
            // Fallback for types without quantize_chunk (F16/BF16 use traits->from_float_ref).
            const ggml_type_traits * tr = ggml_get_type_traits(t);
            if (tr && tr->from_float_ref) {
                const size_t rb = ggml_row_size(t, K);
                for (int64_t r = 0; r < M; ++r) {
                    tr->from_float_ref(src.data() + (size_t) r * (size_t) K, dst.data() + (size_t) r * rb, K);
                }
            }
        }
    }
    return dst;
}

void test_dequant_parity_all_ai_types() {
    struct Case {
        ggml_type type;
        int64_t   K;
        int64_t   M;
    };
    const Case cases[] = {
        { GGML_TYPE_AIT2,         1024, 1024 },
        { GGML_TYPE_AIT3,         1024, 1024 },
        { GGML_TYPE_AIT4,         1024, 1024 },
        { GGML_TYPE_AIT2P,        1024, 1024 },
        { GGML_TYPE_AIT2_U,       256,  32   },
        { GGML_TYPE_AIT3_U,       256,  32   },
        { GGML_TYPE_AIT4_U,       256,  32   },
        { GGML_TYPE_AIT5_U,       256,  32   },
        { GGML_TYPE_AIT2P_U,      256,  32   },
        { GGML_TYPE_AIT4_U,       384,  32   }, // K % 256 != 0 => H128
        { GGML_TYPE_AIT2_U2,      640,  32   }, // H128
        { GGML_TYPE_AIT3_U2,      1280, 32   }, // H256
        { GGML_TYPE_AIT4_U2,      640,  32   },
        { GGML_TYPE_AIT2_U2_512,  512,  32   },
        { GGML_TYPE_AIT3_U2_512,  512,  32   },
        { GGML_TYPE_AIT4_U2_512,  512,  32   },
        { GGML_TYPE_AIF25_U,      256,  32   },
        { GGML_TYPE_AIF25_U2,     640,  32   },
        { GGML_TYPE_AIF25_U2_512, 512,  32   },
        { GGML_TYPE_AIF175_U2,    512,  32   },
        { GGML_TYPE_AI65NL,       256,  32   },
        { GGML_TYPE_AI65NL,       384,  32   }, // H128
        { GGML_TYPE_AI8H,         256,  32   },
        { GGML_TYPE_AI8H,         384,  32   }, // H128
        { GGML_TYPE_AIF25_V3,     256,  32   },
        { GGML_TYPE_AIF25_V3_128, 256,  32   }, // CRITICAL: K%256==0 but V3_128 MUST use H128!
        { GGML_TYPE_AIF35_V3,     256,  32   },
        { GGML_TYPE_AIF35_V3_128, 256,  32   }, // CRITICAL: K%256==0 but V3_128 MUST use H128!
    };

    uint32_t seed = 1001;
    for (const auto & tc : cases) {
        const auto buf = make_valid_ai_payload(tc.type, tc.K, tc.M, 1, seed++);
        const int64_t row_start = (tc.M >= 1024) ? 32 : 16;
        const int64_t row_count = 16;
        const int64_t g = row_start / 16;

        std::vector<float> ref((size_t) row_count * (size_t) tc.K, -999.0f);
        bool ref_ok = false;
        if (tc.type == GGML_TYPE_AI8H) {
            ref_ok = ggml_ai8h_dequantize_slab(buf.data(), tc.K, g, ref.data());
        } else if (tc.type == GGML_TYPE_AIF25_U) {
            const size_t sb = (size_t) (tc.K / 128) * AIF25_UNIT_BYTES;
            aif25_dequantize_slab(buf.data() + (size_t) g * sb, ref.data(), tc.K);
            ref_ok = true;
        } else {
            ref_ok = ggml_ai4_dequantize_slab(tc.type, buf.data(), tc.K, g, ref.data());
        }
        CHECK(ref_ok, "reference decode failed for %s", ggml_type_name(tc.type));

        std::vector<float> got_orig((size_t) row_count * (size_t) tc.K, 0.0f);
        amp_status_t st = amp_dequant_rows_cpu(
            (int32_t) tc.type, buf.data(), buf.size(), tc.K, tc.M, 0,
            row_start, row_count, 1, AMP_DTYPE_F32, got_orig.data());
        CHECK(st == AMP_OK, "amp_dequant_rows_cpu(unrotate=1) failed for %s: %s",
              ggml_type_name(tc.type), amp_last_error());

        // Bit-exact parity.
        CHECK(std::memcmp(ref.data(), got_orig.data(), ref.size() * sizeof(float)) == 0,
              "bit-exact mismatch (unrotate=1) for %s K=%lld", ggml_type_name(tc.type), (long long) tc.K);

        // Verify unrotate=0 followed by amp_fwht_rows_cpu(inverse=1) matches unrotate=1 bit-for-bit!
        std::vector<float> got_rot((size_t) row_count * (size_t) tc.K, 0.0f);
        st = amp_dequant_rows_cpu(
            (int32_t) tc.type, buf.data(), buf.size(), tc.K, tc.M, 0,
            row_start, row_count, 0, AMP_DTYPE_F32, got_rot.data());
        CHECK(st == AMP_OK, "amp_dequant_rows_cpu(unrotate=0) failed for %s: %s",
              ggml_type_name(tc.type), amp_last_error());

        const int32_t rb = amp_type_rot_block((int32_t) tc.type, tc.K);
        if (tc.type == GGML_TYPE_AIF25_V3_128 || tc.type == GGML_TYPE_AIF35_V3_128) {
            CHECK(rb == 128, "%s at K=256 MUST have rb=128 (got %d)", ggml_type_name(tc.type), rb);
        }
        std::vector<float> unrot((size_t) row_count * (size_t) tc.K, 0.0f);
        st = amp_fwht_rows_cpu(got_rot.data(), unrot.data(), row_count, tc.K, rb, 1);
        CHECK(st == AMP_OK, "amp_fwht_rows_cpu failed for %s", ggml_type_name(tc.type));

        for (size_t i = 0; i < ref.size(); ++i) {
            const float diff = std::fabs(ref[i] - unrot[i]);
            CHECK(diff <= 1e-6f * std::max(1.0f, std::fabs(ref[i])),
                  "rot+fwht mismatch for %s at idx %zu: ref=%g unrot=%g",
                  ggml_type_name(tc.type), i, ref[i], unrot[i]);
        }
    }
    std::printf("[PASS] test_dequant_parity_all_ai_types (all 25 AI+ types + H128/H256 + V3_128@K256)\n");
}

void test_dequant_parity_standard_types() {
    const ggml_type types[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0,
        GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_MXFP4,
    };
    const int64_t K = 256, M = 16;
    uint32_t seed = 2001;
    for (ggml_type t : types) {
        const auto buf = make_valid_std_payload(t, K, M, seed++);
        std::vector<float> got((size_t) M * (size_t) K);
        const amp_status_t st = amp_dequant_rows_cpu(
            (int32_t) t, buf.data(), buf.size(), K, M, 0, 0, M, 1, AMP_DTYPE_F32, got.data());
        CHECK(st == AMP_OK, "std dequant failed for %s: %s", ggml_type_name(t), amp_last_error());

        const size_t rb = ggml_row_size(t, K);
        const ggml_type_traits * tr = ggml_get_type_traits(t);
        std::vector<float> ref((size_t) M * (size_t) K);
        for (int64_t r = 0; r < M; ++r) {
            if (t == GGML_TYPE_F32) {
                std::memcpy(ref.data() + (size_t) r * (size_t) K, buf.data() + (size_t) r * rb, (size_t) K * sizeof(float));
            } else {
                tr->to_float(buf.data() + (size_t) r * rb, ref.data() + (size_t) r * (size_t) K, K);
            }
        }
        CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0,
              "std dequant bit-exact mismatch for %s", ggml_type_name(t));
    }

    // Verify non-allowlisted rotated/runtime types are rejected.
    CHECK(!amp_type_is_supported((int32_t) GGML_TYPE_TURBO2_0), "TURBO2_0 must be rejected");
    CHECK(!amp_type_is_supported((int32_t) GGML_TYPE_Q8_CR),    "Q8_CR must be rejected");
    CHECK(!amp_type_is_supported(53),                          "external trellis type 53 must be rejected");
    std::printf("[PASS] test_dequant_parity_standard_types (14 standard types + allowlist rejection)\n");
}

void test_mxfp4_dequant_and_backward_parity() {
    // 1. Metadata & alignment contract checks.
    CHECK(amp_type_is_supported((int32_t) GGML_TYPE_MXFP4) == 1, "MXFP4 must be supported");
    CHECK(amp_type_is_ai_plus((int32_t) GGML_TYPE_MXFP4) == 0, "MXFP4 is non-rotated standard");
    CHECK(amp_type_rot_block((int32_t) GGML_TYPE_MXFP4, 256) == 0, "MXFP4 rot_block must be 0");
    CHECK(amp_type_slab_rows((int32_t) GGML_TYPE_MXFP4) == 1, "MXFP4 slab_rows must be 1");
    CHECK(amp_type_default_tile_dtype((int32_t) GGML_TYPE_MXFP4) == AMP_DTYPE_BF16, "MXFP4 default tile dtype must be BF16");
    CHECK(amp_type_slice_nbytes((int32_t) GGML_TYPE_MXFP4, 64, 3) == 3ull * 2ull * sizeof(block_mxfp4), "MXFP4 slice_nbytes mismatch");
    CHECK(amp_type_slice_nbytes((int32_t) GGML_TYPE_MXFP4, 48, 3) == 0ull, "MXFP4 K%%32!=0 must return 0");

    // 2. Exhaustive nibble (0..15) and boundary E8M0 exponent parity vs dequantize_row_mxfp4.
    const uint8_t exps[] = { 0, 1, 2, 120, 126, 127, 128, 130, 200, 254 };
    const int64_t n_rows = (int64_t) (sizeof(exps) / sizeof(exps[0]));
    const int64_t K_edge = 32;
    std::vector<block_mxfp4> blocks((size_t) n_rows);
    for (int64_t r = 0; r < n_rows; ++r) {
        blocks[(size_t) r].e = exps[r];
        for (int j = 0; j < 16; ++j) {
            // Pack all 16 E2M1 codes into low nibbles and reversed into high nibbles.
            const uint8_t lo = (exps[r] == 254) ? 1u : (uint8_t) j;
            const uint8_t hi = (exps[r] == 254) ? 7u : (uint8_t) (15 - j);
            blocks[(size_t) r].qs[j] = (uint8_t) (lo | (hi << 4));
        }
    }
    const size_t nbytes_edge = blocks.size() * sizeof(block_mxfp4);
    std::vector<float> ref_edge((size_t) n_rows * (size_t) K_edge);
    std::vector<float> got_edge((size_t) n_rows * (size_t) K_edge);
    for (int64_t r = 0; r < n_rows; ++r) {
        dequantize_row_mxfp4(&blocks[(size_t) r], ref_edge.data() + (size_t) r * (size_t) K_edge, K_edge);
    }
    CHECK(amp_dequant_rows_cpu((int32_t) GGML_TYPE_MXFP4, blocks.data(), nbytes_edge,
            K_edge, n_rows, 0, 0, n_rows, 1, AMP_DTYPE_F32, got_edge.data()) == AMP_OK,
          "MXFP4 edge dequant failed: %s", amp_last_error());
    float max_abs_err = 0.0f;
    for (size_t i = 0; i < ref_edge.size(); ++i) {
        if (std::isinf(ref_edge[i])) {
            CHECK(std::isinf(got_edge[i]) && (std::signbit(ref_edge[i]) == std::signbit(got_edge[i])),
                  "MXFP4 inf parity mismatch at %zu", i);
        } else {
            const float err = std::fabs(got_edge[i] - ref_edge[i]);
            max_abs_err = std::max(max_abs_err, err);
            CHECK(err <= 1e-6f, "MXFP4 dequant err=%g > 1e-6 at %zu (ref=%g got=%g)", err, i, ref_edge[i], got_edge[i]);
        }
    }
    CHECK(std::memcmp(ref_edge.data(), got_edge.data(), ref_edge.size() * sizeof(float)) == 0,
          "MXFP4 edge dequant should be bit-exact vs dequantize_row_mxfp4");

    // Non-multiple-of-32 K must fail with AMP_ERR_FORMAT.
    CHECK(amp_dequant_rows_cpu((int32_t) GGML_TYPE_MXFP4, blocks.data(), nbytes_edge,
            48, 1, 0, 0, 1, 1, AMP_DTYPE_F32, got_edge.data()) == AMP_ERR_FORMAT,
          "MXFP4 K%%32!=0 must return AMP_ERR_FORMAT");

    // 3. 3D MoE expert stack + forward/backward dX = dY @ W parity (M>=N and M<N, multi-tile).
    const int64_t K = 256, M = 19, E = 3;
    const size_t slice_b = (size_t) amp_type_slice_nbytes((int32_t) GGML_TYPE_MXFP4, K, M);
    std::vector<uint8_t> moe_buf(slice_b * (size_t) E);
    for (int64_t e = 0; e < E; ++e) {
        const auto s = make_valid_std_payload(GGML_TYPE_MXFP4, K, M, (uint32_t) (5000 + e));
        std::memcpy(moe_buf.data() + (size_t) e * slice_b, s.data(), slice_b);
    }
    const int64_t slice_idx = 2;
    const uint8_t * sptr = moe_buf.data() + (size_t) slice_idx * slice_b;
    std::vector<float> W_ref((size_t) M * (size_t) K);
    for (int64_t m = 0; m < M; ++m) {
        dequantize_row_mxfp4((const block_mxfp4 *) (sptr + (size_t) m * ggml_row_size(GGML_TYPE_MXFP4, K)),
                              W_ref.data() + (size_t) m * (size_t) K, K);
    }
    std::vector<float> W_got((size_t) M * (size_t) K);
    CHECK(amp_dequant_rows_cpu((int32_t) GGML_TYPE_MXFP4, moe_buf.data(), moe_buf.size(),
            K, M, slice_idx, 0, M, 1, AMP_DTYPE_F32, W_got.data()) == AMP_OK,
          "MXFP4 3D slice dequant failed: %s", amp_last_error());
    for (size_t i = 0; i < W_ref.size(); ++i) {
        CHECK(std::fabs(W_got[i] - W_ref[i]) <= 1e-6f, "MXFP4 3D slice err > 1e-6 at %zu", i);
    }

    std::mt19937 rng(5123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t N : { (int64_t) 7, (int64_t) 25 }) { // M >= N and M < N
        std::vector<float> X((size_t) N * (size_t) K), dY((size_t) N * (size_t) M);
        for (float & v : X)  v = dist(rng);
        for (float & v : dY) v = dist(rng);
        std::vector<float> Y_got(dY.size()), dX_got(X.size());
        CHECK(amp_linear_forward_cpu((int32_t) GGML_TYPE_MXFP4, moe_buf.data(), moe_buf.size(),
                K, M, slice_idx, X.data(), AMP_DTYPE_F32, N, Y_got.data(), AMP_DTYPE_F32, 3) == AMP_OK,
              "MXFP4 fwd failed: %s", amp_last_error());
        CHECK(amp_linear_backward_dx_cpu((int32_t) GGML_TYPE_MXFP4, moe_buf.data(), moe_buf.size(),
                K, M, slice_idx, dY.data(), AMP_DTYPE_F32, N, dX_got.data(), AMP_DTYPE_F32, 3) == AMP_OK,
              "MXFP4 bwd failed: %s", amp_last_error());
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t m = 0; m < M; ++m) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) acc += (double) X[n * K + k] * (double) W_ref[m * K + k];
                CHECK(std::fabs((double) Y_got[n * M + m] - acc) <= 1e-5,
                      "MXFP4 fwd mismatch N=%lld n=%lld m=%lld", (long long) N, (long long) n, (long long) m);
            }
            for (int64_t k = 0; k < K; ++k) {
                double acc = 0.0;
                for (int64_t m = 0; m < M; ++m) acc += (double) dY[n * M + m] * (double) W_ref[m * K + k];
                CHECK(std::fabs((double) dX_got[n * K + k] - acc) <= 1e-5,
                      "MXFP4 bwd dX mismatch N=%lld n=%lld k=%lld", (long long) N, (long long) n, (long long) k);
            }
        }
    }

    // 4. Read-only GGUF open roundtrip with 3D MXFP4 expert tensor.
    const std::string path_mx = tmp_path("test_amp_train_mxfp4.gguf");
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "mistral3");
        ggml_init_params p = { 2 * ggml_tensor_overhead() + 4096, nullptr, true };
        ggml_context * mc = ggml_init(p);
        ggml_tensor * te = ggml_new_tensor_3d(mc, GGML_TYPE_MXFP4, K, M, E);
        ggml_set_name(te, "blk.0.ffn_gate_exps.weight");
        te->data = moe_buf.data();
        gguf_add_tensor(g, te);
        CHECK(gguf_write_to_file(g, path_mx.c_str(), false), "failed writing MXFP4 GGUF");
        ggml_free(mc);
        gguf_free(g);
    }
    amp_gguf_handle * hm = nullptr;
    CHECK(amp_gguf_open(path_mx.c_str(), &hm) == AMP_OK, "amp_gguf_open MXFP4 failed: %s", amp_last_error());
    const int64_t tid = amp_gguf_find_tensor(hm, "blk.0.ffn_gate_exps.weight");
    CHECK(tid >= 0, "MXFP4 tensor missing");
    amp_tensor_info_t info{};
    CHECK(amp_gguf_tensor_info(hm, tid, &info) == AMP_OK, "MXFP4 tensor_info failed");
    CHECK(info.ggml_type == (int32_t) GGML_TYPE_MXFP4 && info.default_tile_dtype == AMP_DTYPE_BF16 &&
          info.is_ai_plus == 0 && info.rot_block == 0 && info.slab_rows == 1, "MXFP4 tensor_info metadata mismatch");
    amp_gguf_close(hm);
    std::remove(path_mx.c_str());

    std::printf("[PASS] test_mxfp4_dequant_and_backward_parity (max_abs_err=%g, 16 nibbles, E8M0 bounds, 3D MoE, GGUF, fwd/bwd dX)\n",
                max_abs_err);
}

void test_rotated_forward_and_backward_equivalence() {
    struct Case { ggml_type t; int64_t K; int64_t M; int64_t N; };
    const Case cases[] = {
        { GGML_TYPE_AI65NL,       256, 32, 7  }, // M >= N (rotated shortcut)
        { GGML_TYPE_AI65NL,       256, 16, 24 }, // M < N  (unrotate W path)
        { GGML_TYPE_AI8H,         384, 32, 5  }, // H128
        { GGML_TYPE_AIT4_U,       256, 48, 6  }, // multi-tile (tile_rows=16)
        { GGML_TYPE_AIT4_U2_512,  512, 32, 4  },
        { GGML_TYPE_AIF25_V3_128, 256, 32, 5  }, // H128 at K=256
        { GGML_TYPE_AIF35_V3,     256, 32, 5  },
        { GGML_TYPE_AIF35_V3_128, 256, 32, 5  }, // H128 at K=256
        { GGML_TYPE_Q4_K,         256, 32, 5  }, // non-rotated standard
    };
    std::mt19937 rng(3003);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    for (const auto & tc : cases) {
        const auto buf = amp_type_is_ai_plus((int32_t) tc.t)
            ? make_valid_ai_payload(tc.t, tc.K, tc.M, 1, (uint32_t) (tc.t + tc.N))
            : make_valid_std_payload(tc.t, tc.K, tc.M, (uint32_t) (tc.t + tc.N));

        // Materialize exact original-basis W in F64 for reference.
        std::vector<double> W((size_t) tc.M * (size_t) tc.K);
        CHECK(amp_dequant_rows_cpu((int32_t) tc.t, buf.data(), buf.size(), tc.K, tc.M, 0, 0, tc.M, 1, AMP_DTYPE_F64, W.data()) == AMP_OK,
              "dequant F64 ref failed");

        std::vector<double> X64((size_t) tc.N * (size_t) tc.K);
        std::vector<double> dY64((size_t) tc.N * (size_t) tc.M);
        std::vector<float>  X32(X64.size()), dY32(dY64.size());
        for (size_t i = 0; i < X64.size(); ++i)  { X64[i]  = dist(rng); X32[i]  = (float) X64[i]; }
        for (size_t i = 0; i < dY64.size(); ++i) { dY64[i] = dist(rng); dY32[i] = (float) dY64[i]; }

        // Dense reference Y = X W^T and dX = dY W.
        std::vector<double> Y_ref((size_t) tc.N * (size_t) tc.M, 0.0);
        std::vector<double> dX_ref((size_t) tc.N * (size_t) tc.K, 0.0);
        for (int64_t n = 0; n < tc.N; ++n) {
            for (int64_t m = 0; m < tc.M; ++m) {
                double acc = 0.0;
                for (int64_t k = 0; k < tc.K; ++k) acc += X64[n * tc.K + k] * W[m * tc.K + k];
                Y_ref[n * tc.M + m] = acc;
            }
            for (int64_t k = 0; k < tc.K; ++k) {
                double acc = 0.0;
                for (int64_t m = 0; m < tc.M; ++m) acc += dY64[n * tc.M + m] * W[m * tc.K + k];
                dX_ref[n * tc.K + k] = acc;
            }
        }

        // Test F64 tiled rotated-domain forward & backward.
        std::vector<double> Y64(Y_ref.size()), dX64(dX_ref.size());
        CHECK(amp_linear_forward_cpu((int32_t) tc.t, buf.data(), buf.size(), tc.K, tc.M, 0,
                X64.data(), AMP_DTYPE_F64, tc.N, Y64.data(), AMP_DTYPE_F64, 16) == AMP_OK, "fwd F64 failed");
        CHECK(amp_linear_backward_dx_cpu((int32_t) tc.t, buf.data(), buf.size(), tc.K, tc.M, 0,
                dY64.data(), AMP_DTYPE_F64, tc.N, dX64.data(), AMP_DTYPE_F64, 16) == AMP_OK, "bwd F64 failed");

        double max_y_rel = 0.0, max_dx_rel = 0.0;
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            max_y_rel = std::max(max_y_rel, std::fabs(Y64[i] - Y_ref[i]) / std::max(1.0, std::fabs(Y_ref[i])));
        }
        for (size_t i = 0; i < dX_ref.size(); ++i) {
            max_dx_rel = std::max(max_dx_rel, std::fabs(dX64[i] - dX_ref[i]) / std::max(1.0, std::fabs(dX_ref[i])));
        }
        CHECK(max_y_rel < 1e-6 && max_dx_rel < 1e-6,
              "F64 rotated fwd/bwd mismatch for %s (M=%lld, N=%lld): y_rel=%g dx_rel=%g",
              ggml_type_name(tc.t), (long long) tc.M, (long long) tc.N, max_y_rel, max_dx_rel);

        // Test F32 tiled rotated-domain forward & backward.
        std::vector<float> Y32(Y_ref.size()), dX32(dX_ref.size());
        CHECK(amp_linear_forward_cpu((int32_t) tc.t, buf.data(), buf.size(), tc.K, tc.M, 0,
                X32.data(), AMP_DTYPE_F32, tc.N, Y32.data(), AMP_DTYPE_F32, 16) == AMP_OK, "fwd F32 failed");
        CHECK(amp_linear_backward_dx_cpu((int32_t) tc.t, buf.data(), buf.size(), tc.K, tc.M, 0,
                dY32.data(), AMP_DTYPE_F32, tc.N, dX32.data(), AMP_DTYPE_F32, 16) == AMP_OK, "bwd F32 failed");

        double y_scale = 1.0, dx_scale = 1.0;
        for (double v : Y_ref)  y_scale  = std::max(y_scale,  std::fabs(v));
        for (double v : dX_ref) dx_scale = std::max(dx_scale, std::fabs(v));

        double max_y32_rel = 0.0, max_dx32_rel = 0.0;
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            max_y32_rel = std::max(max_y32_rel, std::fabs((double) Y32[i] - Y_ref[i]) / y_scale);
        }
        for (size_t i = 0; i < dX_ref.size(); ++i) {
            max_dx32_rel = std::max(max_dx32_rel, std::fabs((double) dX32[i] - dX_ref[i]) / dx_scale);
        }
        CHECK(max_y32_rel < 1e-5 && max_dx32_rel < 1e-5,
              "F32 rotated fwd/bwd mismatch for %s: y_rel=%g dx_rel=%g",
              ggml_type_name(tc.t), max_y32_rel, max_dx32_rel);
    }
    std::printf("[PASS] test_rotated_forward_and_backward_equivalence (F64 + F32, M>=N & M<N, multi-tile)\n");
}

void test_gguf_roundtrip_and_guards() {
    const std::string path_ok  = tmp_path("test_amp_train_valid.gguf");
    const std::string path_bad = tmp_path("test_amp_train_bad.gguf");

    auto buf_q = make_valid_ai_payload(GGML_TYPE_AIT4_U, 256, 32, 1, 4001);
    auto buf_e = make_valid_ai_payload(GGML_TYPE_AI65NL, 256, 32, 4, 4002); // 3D MoE [K=256, M=32, E=4]

    // 1. Write valid synthetic AI+ GGUF.
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen35");
        gguf_set_val_u32(g, AIT_FORMAT_VERSION_KEY, AIT_FORMAT_VERSION);
        gguf_set_val_u32(g, "ait.multiplier.117", AIT_MUL_4);

        ggml_init_params p = { 4 * ggml_tensor_overhead() + 4096, nullptr, true };
        ggml_context * mc = ggml_init(p);
        ggml_tensor * tq = ggml_new_tensor_2d(mc, GGML_TYPE_AIT4_U, 256, 32);
        ggml_set_name(tq, "blk.0.attn_q.weight");
        tq->data = buf_q.data();
        ggml_tensor * te = ggml_new_tensor_3d(mc, GGML_TYPE_AI65NL, 256, 32, 4);
        ggml_set_name(te, "blk.0.ffn_gate_exps.weight");
        te->data = buf_e.data();
        gguf_add_tensor(g, tq);
        gguf_add_tensor(g, te);
        CHECK(gguf_write_to_file(g, path_ok.c_str(), false), "failed writing synthetic valid GGUF");
        ggml_free(mc);
        gguf_free(g);
    }

    amp_gguf_handle * h = nullptr;
    CHECK(amp_gguf_open(path_ok.c_str(), &h) == AMP_OK, "amp_gguf_open failed: %s", amp_last_error());
    CHECK(std::strcmp(amp_gguf_arch(h), "qwen35") == 0, "arch mismatch");
    CHECK(amp_gguf_n_tensors(h) == 2, "expected 2 tensors");

    const int64_t idx_e = amp_gguf_find_tensor(h, "blk.0.ffn_gate_exps.weight");
    CHECK(idx_e >= 0, "3D MoE tensor not found");
    amp_tensor_info_t info{};
    CHECK(amp_gguf_tensor_info(h, idx_e, &info) == AMP_OK, "tensor_info failed");
    CHECK(info.n_dims == 3 && info.ne[0] == 256 && info.ne[1] == 32 && info.ne[2] == 4, "3D shape mismatch");
    CHECK(info.default_tile_dtype == AMP_DTYPE_F16, "AI65NL default tile dtype should be F16");

    const void * ptr_e = nullptr;
    size_t nb_e = 0;
    CHECK(amp_gguf_tensor_data(h, idx_e, &ptr_e, &nb_e) == AMP_OK && nb_e == buf_e.size(), "tensor_data failed");
    // Dequantize expert slice 2 and compare against raw buf_e slice 2.
    std::vector<float> w_mmap(32 * 256), w_raw(32 * 256);
    CHECK(amp_dequant_rows_cpu(info.ggml_type, ptr_e, nb_e, 256, 32, 2, 0, 32, 1, AMP_DTYPE_F32, w_mmap.data()) == AMP_OK, "mmap dequant failed");
    CHECK(amp_dequant_rows_cpu(info.ggml_type, buf_e.data(), buf_e.size(), 256, 32, 2, 0, 32, 1, AMP_DTYPE_F32, w_raw.data()) == AMP_OK, "raw dequant failed");
    CHECK(std::memcmp(w_mmap.data(), w_raw.data(), w_mmap.size() * sizeof(float)) == 0, "mmap vs raw 3D slice mismatch");
    amp_gguf_close(h);

    // 2. Missing ait.format_version MUST be rejected.
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen35");
        ggml_init_params p = { 2 * ggml_tensor_overhead() + 4096, nullptr, true };
        ggml_context * mc = ggml_init(p);
        ggml_tensor * tq = ggml_new_tensor_2d(mc, GGML_TYPE_AIT4_U, 256, 32);
        ggml_set_name(tq, "blk.0.attn_q.weight");
        tq->data = buf_q.data();
        gguf_add_tensor(g, tq);
        CHECK(gguf_write_to_file(g, path_bad.c_str(), false), "failed writing bad GGUF");
        ggml_free(mc);
        gguf_free(g);

        amp_gguf_handle * hb = nullptr;
        CHECK(amp_gguf_open(path_bad.c_str(), &hb) == AMP_ERR_FORMAT && hb == nullptr,
              "missing ait.format_version should be rejected");
    }

    // 3. External .scale side tensor MUST be rejected fail-closed.
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen35");
        float one = 1.0f;
        ggml_init_params p = { 2 * ggml_tensor_overhead() + 4096, nullptr, true };
        ggml_context * mc = ggml_init(p);
        ggml_tensor * ts = ggml_new_tensor_1d(mc, GGML_TYPE_F32, 1);
        ggml_set_name(ts, "blk.0.attn_q.weight.scale");
        ts->data = &one;
        gguf_add_tensor(g, ts);
        CHECK(gguf_write_to_file(g, path_bad.c_str(), false), "failed writing scale GGUF");
        ggml_free(mc);
        gguf_free(g);

        amp_gguf_handle * hb = nullptr;
        CHECK(amp_gguf_open(path_bad.c_str(), &hb) == AMP_ERR_FORMAT && hb == nullptr,
              "external .scale side tensor should be rejected");
    }

    std::remove(path_ok.c_str());
    std::remove(path_bad.c_str());
    std::printf("[PASS] test_gguf_roundtrip_and_guards (valid AI+ + 3D MoE + contract fail-closed)\n");
}

void test_offload_planner_and_poison_streamer() {
    constexpr uint64_t MiB = 1024ull * 1024ull;
    constexpr uint64_t GiB = 1024ull * MiB;

    // 1. Qwen 27B Drafter QAT (zero-offload fast path).
    std::vector<uint64_t> q27b_blks(65, 201 * MiB);
    q27b_blks[3] = 282 * MiB;
    std::vector<int32_t> res27(65, 0);
    amp_offload_plan_t plan{};
    CHECK(amp_offload_plan(q27b_blks.data(), nullptr, 65, (uint64_t) (2.24 * GiB), (uint64_t) (3.84 * GiB), 20 * GiB, &plan, res27.data()) == AMP_OK, "plan 27B QAT failed");
    CHECK(plan.fits_budget == 1 && plan.n_offloaded_units == 0 && plan.double_buffer_bytes == 0,
          "27B Drafter QAT should hit zero-offload fast path");

    // 2. Qwen4-35B-A3B LoRA with true max 492 MiB MoE stack.
    std::vector<uint64_t> q35_moe(41, 396 * MiB);
    q35_moe[40] = 492 * MiB; // largest unit is offloaded!
    std::vector<int32_t> res35(41, 0);
    CHECK(amp_offload_plan(q35_moe.data(), nullptr, 41, (uint64_t) (2.48 * GiB), (uint64_t) (3.70 * GiB), 20 * GiB, &plan, res35.data()) == AMP_OK, "plan 35B LoRA failed");
    CHECK(plan.fits_budget == 1 && plan.n_offloaded_units > 0, "35B LoRA should offload overflow MoE stacks");
    CHECK(plan.max_offloaded_unit_bytes == 492 * MiB && plan.double_buffer_bytes == 2 * 492 * MiB,
          "double-buffer must size from true max offloaded unit (492 MiB), not average");
    CHECK(plan.peak_vram_bytes <= 20 * GiB, "peak VRAM exceeded budget");

    // 3. Insufficient budget fails gracefully with fits_budget=0.
    CHECK(amp_offload_plan(q35_moe.data(), nullptr, 41, (uint64_t) (2.48 * GiB), (uint64_t) (19.0 * GiB), 20 * GiB, &plan, res35.data()) == AMP_OK, "insufficient plan should return OK with fits_budget=0");
    CHECK(plan.fits_budget == 0, "expected fits_budget=0");

    // 4. Host MemAvailable query.
    uint64_t avail = 0;
    CHECK(amp_host_mem_available_bytes(&avail) == AMP_OK && avail > 0, "amp_host_mem_available_bytes failed");

    // 5. Poison-slot race-free streamer state machine.
    // Test same-parity consecutive units (0, 2, 4), cache reuse, refcount>0 guard, and generation check!
    amp_streamer_handle * s = nullptr;
    CHECK(amp_streamer_create(6, 2, 0, 0, 1, &s) == AMP_OK, "amp_streamer_create failed");
    alignas(256) uint8_t slot0[512];
    alignas(256) uint8_t slot1[512];
    CHECK(amp_streamer_register_slot(s, 0, slot0, sizeof(slot0)) == AMP_OK, "reg slot0");
    CHECK(amp_streamer_register_slot(s, 1, slot1, sizeof(slot1)) == AMP_OK, "reg slot1");

    std::vector<std::vector<uint8_t>> host_units(6, std::vector<uint8_t>(256));
    for (int u = 0; u < 6; ++u) {
        std::fill(host_units[u].begin(), host_units[u].end(), (uint8_t) (0x10 + u));
        CHECK(amp_streamer_register_unit(s, u, 0, nullptr, host_units[u].data(), 256) == AMP_OK, "reg unit");
    }

    // Acquire unit 0 AND unit 2 concurrently (same parity!), verify both hold exact bytes and slot 2 blocks eviction.
    void * p0 = nullptr; int32_t s0 = -1; uint64_t g0 = 0;
    void * p2 = nullptr; int32_t s2 = -1; uint64_t g2 = 0;
    CHECK(amp_streamer_prefetch_hint(s, 0) == AMP_OK, "prefetch 0");
    CHECK(amp_streamer_acquire(s, 0, nullptr, &p0, &s0, &g0) == AMP_OK, "acquire 0");
    CHECK(amp_streamer_prefetch_hint(s, 2) == AMP_OK, "prefetch 2");
    CHECK(amp_streamer_acquire(s, 2, nullptr, &p2, &s2, &g2) == AMP_OK, "acquire 2");
    CHECK(s0 != s2, "same-parity units 0 and 2 must NOT collide onto the same slot");
    CHECK(((const uint8_t *) p0)[0] == 0x10 && ((const uint8_t *) p2)[0] == 0x12, "unit bytes corrupted");

    // While both slots have refcount=1, prefetch_hint(4) MUST be a safe no-op (never overwrite!),
    // and acquire(4) MUST fail-loud with AMP_ERR_NO_FREE_SLOT!
    CHECK(amp_streamer_prefetch_hint(s, 4) == AMP_OK, "busy prefetch_hint must be safe no-op");
    CHECK(((const uint8_t *) p0)[0] == 0x10 && ((const uint8_t *) p2)[0] == 0x12, "busy prefetch overwrote live slot!");
    void * p4 = nullptr; int32_t s4 = -1; uint64_t g4 = 0;
    CHECK(amp_streamer_acquire(s, 4, nullptr, &p4, &s4, &g4) == AMP_ERR_NO_FREE_SLOT,
          "acquire with all slots in-use must return AMP_ERR_NO_FREE_SLOT");

    // Wrong generation release must be rejected.
    CHECK(amp_streamer_release(s, s0, g0 + 99, nullptr) == AMP_ERR_STATE, "stale generation release must fail");

    // Release unit 0 -> now unit 4 can evict slot s0 cleanly while slot s2 stays intact!
    CHECK(amp_streamer_release(s, s0, g0, nullptr) == AMP_OK, "release 0");
    CHECK(amp_streamer_acquire(s, 4, nullptr, &p4, &s4, &g4) == AMP_OK, "acquire 4");
    CHECK(s4 == s0 && ((const uint8_t *) p4)[0] == 0x14 && ((const uint8_t *) p2)[0] == 0x12, "eviction corrupted live slot");
    // Verify tail beyond 256 B in evicted slot was poisoned with 0xDE.
    CHECK(((const uint8_t *) p4)[300] == 0xDE, "poison_on_evict did not poison tail");

    // Release unit 2 and unit 4, then re-acquire unit 4 -> cache hit with same generation!
    CHECK(amp_streamer_release(s, s2, g2, nullptr) == AMP_OK, "release 2");
    CHECK(amp_streamer_release(s, s4, g4, nullptr) == AMP_OK, "release 4");
    void * p4b = nullptr; int32_t s4b = -1; uint64_t g4b = 0;
    CHECK(amp_streamer_acquire(s, 4, nullptr, &p4b, &s4b, &g4b) == AMP_OK, "re-acquire 4");
    CHECK(s4b == s4 && g4b == g4, "READY slot should be reused with zero re-copy");
    CHECK(amp_streamer_release(s, s4b, g4b, nullptr) == AMP_OK, "final release 4");

    amp_streamer_destroy(s);

    // 6. Verify 1-copy-per-unit sequential streaming with 2 slots and prefetch hints (zero prefetch thrash).
    amp_streamer_handle * sseq = nullptr;
    CHECK(amp_streamer_create(5, 2, 0, 0, 1, &sseq) == AMP_OK, "create seq streamer");
    CHECK(amp_streamer_register_slot(sseq, 0, slot0, sizeof(slot0)) == AMP_OK, "reg seq slot0");
    CHECK(amp_streamer_register_slot(sseq, 1, slot1, sizeof(slot1)) == AMP_OK, "reg seq slot1");
    for (int u = 0; u < 5; ++u) {
        CHECK(amp_streamer_register_unit(sseq, u, 0, nullptr, host_units[u].data(), 256) == AMP_OK, "reg seq unit");
    }
    CHECK(amp_streamer_prefetch_hint(sseq, 0) == AMP_OK, "prefetch 0");
    for (int u = 0; u < 5; ++u) {
        void * pu = nullptr; int32_t su = -1; uint64_t gu = 0;
        CHECK(amp_streamer_acquire(sseq, u, nullptr, &pu, &su, &gu) == AMP_OK, "acquire %d", u);
        if (u + 1 < 5) CHECK(amp_streamer_prefetch_hint(sseq, u + 1) == AMP_OK, "prefetch %d", u + 1);
        CHECK(((const uint8_t *) pu)[0] == (uint8_t) (0x10 + u), "seq unit %d bytes", u);
        CHECK(amp_streamer_release(sseq, su, gu, nullptr) == AMP_OK, "release %d", u);
    }
    uint64_t copies = 0, hits = 0;
    CHECK(amp_streamer_get_stats(sseq, &copies, &hits) == AMP_OK, "get stats");
    CHECK(copies == 5 && hits == 5, "expected 5 copies & 5 prefetch hits, got copies=%llu hits=%llu",
          (unsigned long long) copies, (unsigned long long) hits);
    amp_streamer_destroy(sseq);

    std::printf("[PASS] test_offload_planner_and_poison_streamer (27B/35B plans + poison-slot + 1-copy/unit)\n");
}

void test_lora_export_gguf_contract() {
    const std::string path = tmp_path("test_amp_train_lora.gguf");
    const int64_t K = 64, M = 128, R = 8, E = 4, V = 32;
    std::vector<float> lin_a(K * R, 0.25f), lin_b(R * M, -0.5f);
    std::vector<float> moe_a(K * R * E, 0.125f), moe_b(R * M * E, 0.75f);
    std::vector<float> emb_a(R * V, 0.1f), emb_b(R * K, 0.2f);
    const uint32_t alora[3] = { 10, 20, 30 };

    amp_lora_tensor_desc_t descs[3] = {};
    // 2D linear
    descs[0].base_name    = "blk.0.attn_q.weight";
    descs[0].n_dims       = 2;
    descs[0].ne_a[0] = K; descs[0].ne_a[1] = R;
    descs[0].ne_b[0] = R; descs[0].ne_b[1] = M;
    descs[0].src_dtype    = AMP_DTYPE_F32;
    descs[0].export_dtype = AMP_DTYPE_F16;
    descs[0].data_a       = lin_a.data();
    descs[0].data_b       = lin_b.data();
    // 3D MoE expert stack
    descs[1].base_name    = "blk.0.ffn_gate_exps.weight";
    descs[1].n_dims       = 3;
    descs[1].ne_a[0] = K; descs[1].ne_a[1] = R; descs[1].ne_a[2] = E;
    descs[1].ne_b[0] = R; descs[1].ne_b[1] = M; descs[1].ne_b[2] = E;
    descs[1].src_dtype    = AMP_DTYPE_F32;
    descs[1].export_dtype = AMP_DTYPE_F16;
    descs[1].data_a       = moe_a.data();
    descs[1].data_b       = moe_b.data();
    // Token embedding (non-tied)
    descs[2].base_name    = "token_embd.weight";
    descs[2].n_dims       = 2;
    descs[2].ne_a[0] = R; descs[2].ne_a[1] = V;
    descs[2].ne_b[0] = R; descs[2].ne_b[1] = K;
    descs[2].src_dtype    = AMP_DTYPE_F32;
    descs[2].export_dtype = AMP_DTYPE_F16;
    descs[2].data_a       = emb_a.data();
    descs[2].data_b       = emb_b.data();

    // Tied embeddings MUST reject token_embd.weight.
    CHECK(amp_lora_export_gguf(path.c_str(), "qwen35", 16.0f, descs, 3, alora, 3, 1) == AMP_ERR_FORMAT,
          "tied embeddings must reject token_embd LoRA");

    // Non-tied export succeeds.
    CHECK(amp_lora_export_gguf(path.c_str(), "qwen35", 16.0f, descs, 3, alora, 3, 0) == AMP_OK,
          "amp_lora_export_gguf failed: %s", amp_last_error());

    // Reload via gguf_init_from_file and verify EVERY invariant from src/llama-adapter.cpp!
    ggml_context * mc = nullptr;
    gguf_init_params gp = { true, &mc };
    gguf_context * gc = gguf_init_from_file(path.c_str(), gp);
    CHECK(gc != nullptr && mc != nullptr, "failed reloading exported LoRA GGUF");

    auto get_str = [&](const char * k) -> std::string {
        int id = gguf_find_key(gc, k);
        return id < 0 ? "" : std::string(gguf_get_val_str(gc, id));
    };
    CHECK(get_str("general.type") == "adapter", "general.type mismatch");
    CHECK(get_str("general.architecture") == "qwen35", "general.architecture mismatch");
    CHECK(get_str("adapter.type") == "lora", "adapter.type mismatch");
    const int aid = gguf_find_key(gc, "adapter.lora.alpha");
    CHECK(aid >= 0 && std::fabs(gguf_get_val_f32(gc, aid) - 16.0f) < 1e-6f, "alpha mismatch");
    const int tid = gguf_find_key(gc, "adapter.lora.alora_invocation_tokens");
    CHECK(tid >= 0 && gguf_get_arr_n(gc, tid) == 3, "alora tokens mismatch");
    CHECK(gguf_get_n_tensors(gc) == 6, "expected 6 tensors (3 pairs)");

    ggml_tensor * qa = ggml_get_tensor(mc, "blk.0.attn_q.weight.lora_a");
    ggml_tensor * qb = ggml_get_tensor(mc, "blk.0.attn_q.weight.lora_b");
    CHECK(qa && qb && qa->ne[0] == K && qa->ne[1] == R && qb->ne[0] == R && qb->ne[1] == M, "2D LoRA shape mismatch");
    CHECK(qa->type == GGML_TYPE_F16 && qb->type == GGML_TYPE_F16, "2D LoRA type mismatch");

    ggml_tensor * ma = ggml_get_tensor(mc, "blk.0.ffn_gate_exps.weight.lora_a");
    ggml_tensor * mb = ggml_get_tensor(mc, "blk.0.ffn_gate_exps.weight.lora_b");
    CHECK(ma && mb && ma->ne[0] == K && ma->ne[1] == R && ma->ne[2] == E &&
          mb->ne[0] == R && mb->ne[1] == M && mb->ne[2] == E, "3D MoE LoRA shape mismatch");

    ggml_tensor * ea = ggml_get_tensor(mc, "token_embd.weight.lora_a");
    ggml_tensor * eb = ggml_get_tensor(mc, "token_embd.weight.lora_b");
    CHECK(ea && eb && ea->ne[0] == R && ea->ne[1] == V && eb->ne[0] == R && eb->ne[1] == K, "token_embd LoRA shape mismatch");

    ggml_free(mc);
    gguf_free(gc);
    std::remove(path.c_str());

    // Reject output_tier* target (matches llama-adapter.cpp line 343).
    descs[0].base_name = "output_tier0.weight";
    CHECK(amp_lora_export_gguf(path.c_str(), "qwen35", 16.0f, descs, 1, nullptr, 0, 0) == AMP_ERR_FORMAT,
          "output_tier target must be rejected");
    std::printf("[PASS] test_lora_export_gguf_contract (2D + 3D MoE + token_embd + aLoRA + tied guard)\n");
}

void test_aif35_v3_roundtrip_and_parity() {
    // Exact Nano expert pair byte checks: 768x4096 => 1,400,832 B/mat (2,801,664 B/pair)
    CHECK(amp_type_is_supported((int32_t) GGML_TYPE_AIF35_V3) == 1, "AIF35_V3 must be supported");
    CHECK(amp_type_is_supported((int32_t) GGML_TYPE_AIF35_V3_128) == 1, "AIF35_V3_128 must be supported");
    CHECK(amp_type_is_ai_plus((int32_t) GGML_TYPE_AIF35_V3) == 1, "AIF35_V3 is AI+");
    CHECK(amp_type_rot_block((int32_t) GGML_TYPE_AIF35_V3, 768) == 256, "AIF35_V3 rot_block must be 256");
    CHECK(amp_type_rot_block((int32_t) GGML_TYPE_AIF35_V3_128, 256) == 128, "AIF35_V3_128 rot_block must be 128 even at K=256");
    CHECK(amp_type_slab_rows((int32_t) GGML_TYPE_AIF35_V3) == 16, "AIF35_V3 slab_rows must be 16");
    CHECK(amp_type_slice_nbytes((int32_t) GGML_TYPE_AIF35_V3, 768, 4096) == 1400832ull, "AIF35_V3 768x4096 slice bytes mismatch");
    CHECK(amp_type_slice_nbytes((int32_t) GGML_TYPE_AIF35_V3, 4096, 768) == 1400832ull, "AIF35_V3 4096x768 slice bytes mismatch");
    CHECK(amp_type_slice_nbytes((int32_t) GGML_TYPE_AIF35_V3, 384, 32) == 0ull, "AIF35_V3 K%%256!=0 must return 0");
    CHECK(amp_type_slice_nbytes((int32_t) GGML_TYPE_AIF35_V3_128, 384, 32) == 2ull * 3ull * AIF35_V3_SPAN128_BYTES,
          "AIF35_V3_128 384x32 slice bytes mismatch");

    // Quantize real FP32 matrices with ggml-aif35v3.c and verify bit-exact dequant + <=1e-5 fwd/bwd parity.
    struct Case { ggml_type t; int64_t K; int64_t M; int64_t E; };
    const Case cases[] = {
        { GGML_TYPE_AIF35_V3,     256, 32, 2 },
        { GGML_TYPE_AIF35_V3_128, 256, 32, 1 },
        { GGML_TYPE_AIF35_V3_128, 384, 32, 2 },
    };
    float global_max_abs = 0.0f;
    std::mt19937 rng(6157);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    for (const auto & tc : cases) {
        const size_t slice_b = (size_t) amp_type_slice_nbytes((int32_t) tc.t, tc.K, tc.M);
        std::vector<uint8_t> enc(slice_b * (size_t) tc.E);
        for (int64_t e = 0; e < tc.E; ++e) {
            std::vector<float> src((size_t) tc.M * (size_t) tc.K);
            for (float & v : src) v = dist(rng);
            const size_t nb = (tc.t == GGML_TYPE_AIF35_V3)
                ? quantize_aif35_v3(src.data(), enc.data() + (size_t) e * slice_b, tc.M, tc.K, nullptr)
                : quantize_aif35_v3_128(src.data(), enc.data() + (size_t) e * slice_b, tc.M, tc.K, nullptr);
            CHECK(nb == slice_b, "quantize_aif35_v3* returned %zu != %zu", nb, slice_b);
        }
        const int64_t sidx = tc.E - 1;
        const uint8_t * sptr = enc.data() + (size_t) sidx * slice_b;
        std::vector<float> ref((size_t) tc.M * (size_t) tc.K);
        std::vector<float> got((size_t) tc.M * (size_t) tc.K);
        std::vector<float> rot((size_t) tc.M * (size_t) tc.K);
        std::vector<float> unrot((size_t) tc.M * (size_t) tc.K);
        for (int64_t g = 0; g < tc.M / 16; ++g) {
            CHECK(ggml_aif35_v3_dequantize_slab(tc.t, sptr, tc.K, g, ref.data() + (size_t) g * 16u * (size_t) tc.K),
                  "ggml_aif35_v3_dequantize_slab failed");
        }
        CHECK(amp_dequant_rows_cpu((int32_t) tc.t, enc.data(), enc.size(), tc.K, tc.M, sidx, 0, tc.M, 1, AMP_DTYPE_F32, got.data()) == AMP_OK,
              "amp_dequant_rows_cpu(AIF35_V3, unrotate=1) failed: %s", amp_last_error());
        CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0,
              "AIF35_V3 dequant MUST be bit-exact vs ggml_aif35_v3_dequantize_slab");
        CHECK(amp_dequant_rows_cpu((int32_t) tc.t, enc.data(), enc.size(), tc.K, tc.M, sidx, 0, tc.M, 0, AMP_DTYPE_F32, rot.data()) == AMP_OK,
              "amp_dequant_rows_cpu(AIF35_V3, unrotate=0) failed");
        const int32_t rb = amp_type_rot_block((int32_t) tc.t, tc.K);
        CHECK(amp_fwht_rows_cpu(rot.data(), unrot.data(), tc.M, tc.K, rb, 1) == AMP_OK, "amp_fwht_rows_cpu failed");
        for (size_t i = 0; i < ref.size(); ++i) {
            const float err = std::fabs(ref[i] - unrot[i]);
            global_max_abs = std::max(global_max_abs, err);
            CHECK(err <= 1e-5f, "AIF35_V3 rot+fwht err=%g > 1e-5 at %zu", err, i);
        }

        // 3D GGUF open roundtrip
        const std::string path_v3 = tmp_path("test_amp_train_aif35v3.gguf");
        if (tc.t == GGML_TYPE_AIF35_V3) {
            gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", "nemochonk");
            ggml_init_params p = { 2 * ggml_tensor_overhead() + 4096, nullptr, true };
            ggml_context * mc = ggml_init(p);
            ggml_tensor * te = ggml_new_tensor_3d(mc, tc.t, tc.K, tc.M, tc.E);
            ggml_set_name(te, "blk.0.ffn_up_exps.weight");
            te->data = enc.data();
            gguf_add_tensor(g, te);
            CHECK(gguf_write_to_file(g, path_v3.c_str(), false), "failed writing AIF35_V3 GGUF");
            ggml_free(mc);
            gguf_free(g);
            amp_gguf_handle * hv = nullptr;
            CHECK(amp_gguf_open(path_v3.c_str(), &hv) == AMP_OK, "amp_gguf_open AIF35_V3 failed: %s", amp_last_error());
            const int64_t tid = amp_gguf_find_tensor(hv, "blk.0.ffn_up_exps.weight");
            CHECK(tid >= 0, "AIF35_V3 tensor missing");
            amp_tensor_info_t info{};
            CHECK(amp_gguf_tensor_info(hv, tid, &info) == AMP_OK, "AIF35_V3 tensor_info failed");
            CHECK(info.ggml_type == (int32_t) GGML_TYPE_AIF35_V3 && info.is_ai_plus == 1 && info.rot_block == 256 && info.slab_rows == 16,
                  "AIF35_V3 tensor_info metadata mismatch");
            amp_gguf_close(hv);
            std::remove(path_v3.c_str());
        }
    }
    std::printf("[PASS] test_aif35_v3_roundtrip_and_parity (bit-exact vs ggml-aif35v3.c, max_rot_fwht_abs_err=%g, 3D MoE GGUF)\n",
                global_max_abs);
}

} // namespace

int main() {
    test_dequant_parity_all_ai_types();
    test_dequant_parity_standard_types();
    test_mxfp4_dequant_and_backward_parity();
    test_aif35_v3_roundtrip_and_parity();
    test_rotated_forward_and_backward_equivalence();
    test_gguf_roundtrip_and_guards();
    test_offload_planner_and_poison_streamer();
    test_lora_export_gguf_contract();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d test(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL C++ UNIT TESTS PASSED!\n");
    return 0;
}
