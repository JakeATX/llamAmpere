// Unit test for llama_type_is_trellis_or_ampint(), llama_type_is_low_bit_legacy_scalar_quant(),
// and llama_model_is_scalar_quant() (declared in internal src/llama-ext.h).
// Covers:
//   (a) Full-precision F16/BF16/F8 trunk -> no notice (false)
//   (b) AmpInteger trunk + Q8_0 embd/output (or mixed scalar) -> no notice (false)
//   (c) EXL3 trunk + Q8_0 embd/output -> no notice (false)
//   (d) High-bit / first-party scalar trunks (NVFP4, MXFP4, Q8_0, Q6_K, IQ4_NL) -> no notice (false)
//   (e) BF16 trunk + single Q8_0 blk.* tensor -> no notice (false)
//   (f) Low-bit legacy scalar trunks (Q2_K..Q5_K, Q4_0..Q5_1, IQ1_*..IQ4_XS) -> notice (true)

#include "../src/llama-ext.h"
#include "../src/llama-model.h"
#include "llama.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_fail++; \
    } \
} while (0)

struct dummy_model : public llama_model_base {
    explicit dummy_model(const llama_model_params & mp) : llama_model_base(mp) {}
    void load_arch_hparams(llama_model_loader &) override {}
    void load_arch_tensors(llama_model_loader &) override {}
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override { return nullptr; }
};

static bool check_synthetic_model(const std::vector<std::pair<const char *, enum ggml_type>> & specs) {
    struct ggml_init_params gp = {
        /*.mem_size   =*/ 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ctx = ggml_init(gp);
    CHECK(ctx != nullptr);

    struct llama_model_params mp = llama_model_default_params();
    dummy_model m(mp);
    for (const auto & [name, type] : specs) {
        struct ggml_tensor * t = ggml_new_tensor_1d(ctx, type, 1024);
        CHECK(t != nullptr);
        ggml_set_name(t, name);
        m.tensors_by_name.emplace_back(name, t);
    }
    const bool res = llama_model_is_scalar_quant(&m);
    ggml_free(ctx);
    return res;
}

int main() {
    // Null guard
    CHECK(!llama_model_is_scalar_quant(nullptr));

    // Trellis / AmpInteger / EXL3 types -> trellis=true, legacy_low_bit=false
    for (enum ggml_type tt : {
            GGML_TYPE_EXL3_2, GGML_TYPE_EXL3_4, GGML_TYPE_EXL3_8,
            GGML_TYPE_EXL3B_4, GGML_TYPE_EXL3M_4, GGML_TYPE_EXL3T_4,
            GGML_TYPE_EXL3_2_5, GGML_TYPE_EXL3_3_5, GGML_TYPE_EXL3_MIX,
            GGML_TYPE_EXL3N_4, GGML_TYPE_EXL3N128_4,
            GGML_TYPE_AIT2, GGML_TYPE_AIT4, GGML_TYPE_AIT2P,
            GGML_TYPE_AIT5_U, GGML_TYPE_AIT4_U2_512,
            GGML_TYPE_AIF25_U, GGML_TYPE_AIF25_U2_512, GGML_TYPE_AIF175_U2,
            GGML_TYPE_AI65NL, GGML_TYPE_AIT5V_U2_512, GGML_TYPE_AIT4V_U2_512,
            GGML_TYPE_AIT2V, GGML_TYPE_AIT25V2, GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2,
            GGML_TYPE_AIT175V, GGML_TYPE_AIT1V, GGML_TYPE_AIT1V_T2B,
            GGML_TYPE_AI8H, GGML_TYPE_S4G64,
            GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128,
            GGML_TYPE_AIF35_V3, GGML_TYPE_AIF35_V3_128 }) {
        CHECK(llama_type_is_trellis_or_ampint(tt));
        CHECK(!llama_type_is_low_bit_legacy_scalar_quant(tt));
    }

    // Excluded non-trellis types (float, F8, high-bit, NVFP4, MXFP4, Q6_K, IQ4_NL) -> both false
    for (enum ggml_type ex : {
            GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
            GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E8M0,
            GGML_TYPE_Q8_0, GGML_TYPE_Q8_1, GGML_TYPE_Q8_K,
            GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL,
            GGML_TYPE_NVFP4, GGML_TYPE_MXFP4 }) {
        CHECK(!llama_type_is_trellis_or_ampint(ex));
        CHECK(!llama_type_is_low_bit_legacy_scalar_quant(ex));
    }

    // (a) Full-precision F16 / BF16 / F8 trunk -> no notice
    CHECK(!check_synthetic_model({
        { "token_embd.weight",     GGML_TYPE_F16 },
        { "blk.0.attn_q.weight",   GGML_TYPE_F16 },
        { "blk.0.ffn_down.weight", GGML_TYPE_BF16 },
        { "blk.0.scale.weight",    GGML_TYPE_F8_E4M3 },
        { "output.weight",         GGML_TYPE_F16 },
    }));

    // (b) AmpInteger trunk + Q8_0 embd/output + mixed Q4_K -> no notice
    CHECK(!check_synthetic_model({
        { "token_embd.weight",     GGML_TYPE_Q8_0 },
        { "output.weight",         GGML_TYPE_Q8_0 },
        { "blk.0.attn_q.weight",   GGML_TYPE_AI8H },
        { "blk.0.ffn_gate.weight", GGML_TYPE_AIT4_U2_512 },
        { "blk.0.ffn_down.weight", GGML_TYPE_Q4_K },
    }));

    // (c) EXL3 trunk + Q8_0 embd/output -> no notice
    CHECK(!check_synthetic_model({
        { "token_embd.weight",     GGML_TYPE_Q8_0 },
        { "output.weight",         GGML_TYPE_Q8_0 },
        { "blk.0.attn_q.weight",   GGML_TYPE_EXL3_4 },
        { "blk.0.ffn_up.weight",   GGML_TYPE_EXL3B_3 },
    }));

    // (d) Excluded scalar trunks (NVFP4, MXFP4, Q8_0, Q6_K, IQ4_NL) -> NO notice
    for (enum ggml_type ex_t : { GGML_TYPE_NVFP4, GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL }) {
        CHECK(!check_synthetic_model({
            { "token_embd.weight",      GGML_TYPE_Q8_0 },
            { "output.weight",          GGML_TYPE_Q8_0 },
            { "blk.0.attn_norm.weight", GGML_TYPE_F32 },
            { "blk.0.attn_q.weight",    ex_t },
            { "blk.0.ffn_down.weight",  ex_t },
        }));
    }

    // (e) BF16 trunk + single Q8_0 blk.* tensor -> NO notice
    CHECK(!check_synthetic_model({
        { "token_embd.weight",     GGML_TYPE_BF16 },
        { "output.weight",         GGML_TYPE_BF16 },
        { "blk.0.attn_q.weight",   GGML_TYPE_BF16 },
        { "blk.0.ffn_down.weight", GGML_TYPE_Q8_0 },
    }));

    // (f) Low-bit legacy scalar trunks -> notice (true)
    for (enum ggml_type legacy_t : {
            GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
            GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
            GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
            GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS }) {
        CHECK(llama_type_is_low_bit_legacy_scalar_quant(legacy_t));
        CHECK(check_synthetic_model({
            { "token_embd.weight",      GGML_TYPE_Q8_0 },
            { "output.weight",          GGML_TYPE_Q8_0 },
            { "blk.0.attn_norm.weight", GGML_TYPE_F32 },
            { "blk.0.attn_q.weight",    legacy_t },
            { "blk.0.ffn_down.weight",  legacy_t },
        }));
    }

    // Non-trunk-only Q4_K (embedding table only, BF16 trunk) -> NO notice
    CHECK(!check_synthetic_model({
        { "token_embd.weight",     GGML_TYPE_Q4_K },
        { "output.weight",         GGML_TYPE_Q4_K },
        { "blk.0.attn_q.weight",   GGML_TYPE_BF16 },
    }));

    if (g_fail != 0) {
        std::fprintf(stderr, "test-scalar-quant-warn: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("test-scalar-quant-warn: ALL CHECKS PASSED\n");
    return 0;
}
