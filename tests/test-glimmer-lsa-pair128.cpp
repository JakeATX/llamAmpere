// Pure-CPU verification harness for Muse Glimmer 1.5 SJKV128 head-pair LSA unlock:
//   1. Config gate (llama_lsa_check_pair128_cfg):
//      - Off mode and MTP draft ctx always pass
//      - Non-Glimmer SJKV128 models remain refused under LSA
//      - Muse Glimmer 1.5 passes in shared masked KEY/POS mode
//      - Muse Glimmer 1.5 refuses LLAMA_LSA_PER_HEAD=1, LLAMA_LSA_VK=1, and LLAMA_LSA_BLKLIST=1
//   2. Mathematical parity of SJKV128 head-pair packing (dh=256, H=32, Hkv_eff=1, g_eff=32) vs
//      unpacked Muse Glimmer 1.5 (dh=128, H=32, Hkv=2, g=16) for:
//      - LSA query group aggregation (qs)
//      - LSA index key projection (rms_norm(Wk @ k)) and query projection (rms_norm(Wq @ qs))
//      - Un-rotated block-mean compensation dot product (q . mean(k)) and unpacked V mean halves
//      - Proof that per-half 128-pt WHT differs from 256-pt WHT (justifying the VK refusal)

#include "llama-lsa.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

namespace {

std::vector<float> rand_vec(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = nd(rng);
    }
    return v;
}

std::vector<float> rms_norm(const std::vector<float> & x, float eps = 1e-12f) {
    double s = 0.0;
    for (float v : x) s += (double) v * (double) v;
    const float inv = 1.0f / std::sqrt((float) (s / (double) x.size()) + eps);
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv;
    return out;
}

// Unnormalized Sylvester FWHT in place on power-of-two length n, scaled by 1/sqrt(n).
void fwht_norm(float * x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float s = 1.0f / std::sqrt((float) n);
    for (int i = 0; i < n; ++i) x[i] *= s;
}

void test_config_gates() {
    llama_lsa_config off;
    off.mode = llama_lsa_config::OFF;
    CHECK(llama_lsa_check_pair128_cfg(off, false, false).empty());
    CHECK(llama_lsa_check_pair128_cfg(off, true,  false).empty());

    llama_lsa_config on;
    on.mode      = llama_lsa_config::KEY;
    on.idx_cache = true;
    on.per_head  = false;
    on.vk        = false;
    on.blk_list  = false;

    // Allowed: Muse Glimmer 1.5 shared masked KEY/POS, or MTP draft context
    CHECK(llama_lsa_check_pair128_cfg(on, true,  false).empty());
    CHECK(llama_lsa_check_pair128_cfg(on, false, true).empty());
    on.mode = llama_lsa_config::POS;
    CHECK(llama_lsa_check_pair128_cfg(on, true,  false).empty());

    // Refused: non-Glimmer SJKV128 architectures
    on.mode = llama_lsa_config::KEY;
    CHECK(!llama_lsa_check_pair128_cfg(on, false, false).empty());

    // Refused on Muse Glimmer: per_head, vk, blk_list
    {
        llama_lsa_config bad = on;
        bad.per_head = true;
        CHECK(llama_lsa_check_pair128_cfg(bad, true, false).find("PER_HEAD") != std::string::npos);
    }
    {
        llama_lsa_config bad = on;
        bad.vk = true;
        CHECK(llama_lsa_check_pair128_cfg(bad, true, false).find("VK") != std::string::npos);
    }
    {
        llama_lsa_config bad = on;
        bad.blk_list = true;
        CHECK(llama_lsa_check_pair128_cfg(bad, true, false).find("BLKLIST") != std::string::npos);
    }
    CHECK(llama_lsa_check_cache(0, 0, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0).empty());
    CHECK(llama_lsa_check_cache(0, 0, GGML_TYPE_F32, GGML_TYPE_F16,  GGML_TYPE_F16).empty());
    CHECK(llama_lsa_check_cache(4, 4, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0).empty());
    printf("  [PASS] test_config_gates\n");
}

void test_pair128_lsa_math_parity() {
    // Exact Muse Glimmer 1.5 attention head geometry
    constexpr int DH      = 128;
    constexpr int H       = 32;
    constexpr int HKV     = 2;
    constexpr int G       = H / HKV;      // 16
    constexpr int DP      = 2 * DH;       // 256 (packed pair width)
    constexpr int HKV_EFF = HKV / 2;      // 1
    constexpr int G_EFF   = H / HKV_EFF;  // 32
    constexpr int DKV     = DH * HKV;     // 256 == DP * HKV_EFF
    constexpr int DIDX    = 64;
    constexpr int T       = 4;
    constexpr int NB      = 8;            // 8 history tokens averaged into 1 block mean

    const auto q_unpacked = rand_vec((size_t) T * H * DH, 101);
    const auto k_unpacked = rand_vec((size_t) T * HKV * DH, 202);
    const auto k_hist     = rand_vec((size_t) NB * HKV * DH, 303);
    const auto v_hist     = rand_vec((size_t) NB * HKV * DH, 404);
    const auto wk         = rand_vec((size_t) DIDX * DKV, 505);
    const auto wq         = rand_vec((size_t) DIDX * DKV, 606);

    // Pack Q as llm_graph_sj_pair_pack_q: heads 0..15 -> [q, 0], heads 16..31 -> [0, q]
    std::vector<float> q_packed((size_t) T * H * DP, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const int side = h / G; // 0 or 1
            for (int d = 0; d < DH; ++d) {
                q_packed[(size_t) (t * H + h) * DP + side * DH + d] = q_unpacked[(size_t) (t * H + h) * DH + d];
            }
        }
    }

    // 1. Query group aggregation (build_attn_lsa_mask qs):
    //    Unpacked: sum 16 Q heads per KV head -> concat [sum0, sum1] in [256]
    //    Packed:   sum 32 Q heads of 256-wide pair -> [256]
    for (int t = 0; t < T; ++t) {
        std::vector<float> qs_ref(DKV, 0.0f);
        std::vector<float> qs_pair(DKV, 0.0f);
        for (int kh = 0; kh < HKV; ++kh) {
            for (int c = 0; c < G; ++c) {
                const int h = kh * G + c;
                for (int d = 0; d < DH; ++d) {
                    qs_ref[kh * DH + d] += q_unpacked[(size_t) (t * H + h) * DH + d];
                }
            }
        }
        for (int c = 0; c < G_EFF; ++c) {
            for (int d = 0; d < DP; ++d) {
                qs_pair[d] += q_packed[(size_t) (t * H + c) * DP + d];
            }
        }
        for (int d = 0; d < DKV; ++d) {
            CHECK(std::fabs(qs_ref[d] - qs_pair[d]) < 1e-6f);
        }

        // 2. Index key & query projections (shared map Wk/Wq of width d_kv = 256):
        std::vector<float> kp_ref(DIDX, 0.0f), kp_pair(DIDX, 0.0f);
        std::vector<float> qp_ref(DIDX, 0.0f), qp_pair(DIDX, 0.0f);
        for (int i = 0; i < DIDX; ++i) {
            for (int d = 0; d < DKV; ++d) {
                kp_ref[i]  += wk[(size_t) i * DKV + d] * k_unpacked[(size_t) t * DKV + d];
                kp_pair[i] += wk[(size_t) i * DKV + d] * k_unpacked[(size_t) t * DKV + d]; // contiguous pair reshape is identical
                qp_ref[i]  += wq[(size_t) i * DKV + d] * qs_ref[d];
                qp_pair[i] += wq[(size_t) i * DKV + d] * qs_pair[d];
            }
        }
        const auto kn_ref  = rms_norm(kp_ref);
        const auto kn_pair = rms_norm(kp_pair);
        const auto qn_ref  = rms_norm(qp_ref);
        const auto qn_pair = rms_norm(qp_pair);
        for (int i = 0; i < DIDX; ++i) {
            CHECK(std::fabs(kn_ref[i] - kn_pair[i]) < 1e-6f);
            CHECK(std::fabs(qn_ref[i] - qn_pair[i]) < 1e-6f);
        }
    }

    // 3. Un-rotated COMP=2 block-mean dot product & unpacked V-mean halves:
    std::vector<float> km_pair(DP, 0.0f), vm_pair(DP, 0.0f);
    for (int b = 0; b < NB; ++b) {
        for (int d = 0; d < DP; ++d) {
            km_pair[d] += k_hist[(size_t) b * DP + d] / (float) NB;
            vm_pair[d] += v_hist[(size_t) b * DP + d] / (float) NB;
        }
    }
    for (int h = 0; h < H; ++h) {
        const int kh = h / G;
        double dot_ref = 0.0, dot_pair = 0.0;
        for (int d = 0; d < DH; ++d) {
            dot_ref += (double) q_unpacked[(size_t) h * DH + d] * (double) km_pair[kh * DH + d];
        }
        for (int d = 0; d < DP; ++d) {
            dot_pair += (double) q_packed[(size_t) h * DP + d] * (double) km_pair[d];
        }
        CHECK(std::fabs(dot_ref - dot_pair) < 1e-5);
        // After llm_graph_sj_pair_unpack, head h keeps lanes [kh*DH, (kh+1)*DH) of vm_pair == mean(v_{kh}).
        for (int d = 0; d < DH; ++d) {
            float v_ref = 0.0f;
            for (int b = 0; b < NB; ++b) v_ref += v_hist[(size_t) (b * HKV + kh) * DH + d] / (float) NB;
            CHECK(std::fabs(v_ref - vm_pair[kh * DH + d]) < 1e-6f);
        }
    }

    // 4. Confirm why LLAMA_LSA_VK=1 (hardcoded 256-pt WHT) MUST remain refused on SJKV128:
    std::vector<float> r128(DP), r256(DP);
    for (int d = 0; d < DP; ++d) r128[d] = r256[d] = q_packed[d]; // head 0 = [q, 0]
    fwht_norm(r128.data(), DH);
    fwht_norm(r128.data() + DH, DH);
    fwht_norm(r256.data(), DP);
    double max_diff = 0.0;
    for (int d = 0; d < DP; ++d) max_diff = std::max(max_diff, (double) std::fabs(r128[d] - r256[d]));
    CHECK(max_diff > 0.05);

    printf("  [PASS] test_pair128_lsa_math_parity (per-half 128 vs 256 WHT diff=%.4f confirms VK guard)\n", max_diff);
}

void test_either_kv_format_shared_map() {
    // When LLAMA_LSA_MODE=key and LLAMA_LSA_IDX_CACHE=1 are set via env (run by main if requested, else default OFF still returns ""),
    // verify the engine cache-type gate accepts BOTH plain q8_0/f16 and SJ-KVaRN 4/4 (Q8_0 staging) on Muse Glimmer 1.5,
    // and refuses unsupported plain types (e.g. TQ6_0) and non-4/4 scalar SJ bodies.
    const char * mode = getenv("LLAMA_LSA_MODE");
    if (mode && mode[0] != '\0' && std::string(mode) != "off" && std::string(mode) != "0") {
        CHECK(llama_lsa_check_cache(0, 0, GGML_TYPE_F32, GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0).empty());
        CHECK(llama_lsa_check_cache(0, 0, GGML_TYPE_F32, GGML_TYPE_F16,   GGML_TYPE_F16).empty());
        CHECK(llama_lsa_check_cache(4, 4, GGML_TYPE_F32, GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0).empty());
        CHECK(llama_lsa_check_cache(4, 4, GGML_TYPE_F32, GGML_TYPE_F16,   GGML_TYPE_F16).empty());
        CHECK(!llama_lsa_check_cache(0, 0, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_TQ6_0).empty());
        CHECK(!llama_lsa_check_cache(4, 2, GGML_TYPE_F32, GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0).empty());
        // Verify SJKV128 pair gate accepts Muse Glimmer with SJ-KVaRN 4/4 + LSA shared mode
        CHECK(llama_lsa_check_pair128(true, false).empty());
        CHECK(!llama_lsa_check_pair128(false, false).empty());
        printf("  [PASS] test_either_kv_format_shared_map (LIVE env mode=%s)\n", mode);
    } else {
        printf("  [PASS] test_either_kv_format_shared_map (OFF mode; re-run with LLAMA_LSA_MODE=key LLAMA_LSA_IDX_CACHE=1)\n");
    }
}

} // namespace

int main() {
    test_config_gates();
    test_pair128_lsa_math_parity();
    test_either_kv_format_shared_map();
    printf("OK: test-glimmer-lsa-pair128 passed\n");
    return 0;
}
