// Unit test for llama_type_is_trellis_or_ampint() and llama_model_is_scalar_quant().
// Covers:
//   (a) Full-precision F16/BF16 trunk -> no warn (false)
//   (b) AmpInteger trunk + Q8_0 embd/output -> no warn (false)
//   (c) EXL3 trunk + Q8_0 embd/output -> no warn (false)
//   (d) Q4_K / IQ2_XS / NVFP4 / Q8_0 trunk -> warns (true)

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

    // Pure type classifier: trellis / AmpInteger / EXL3 -> true
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3_2));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3_4));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3_8));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3B_4));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3M_4));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3T_4));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3_2_5));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3_3_5));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3_MIX));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3N_4));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_EXL3N128_4));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT2));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT4));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT2P));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT5_U));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT4_U2_512));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIF25_U));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIF25_U2_512));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIF175_U2));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AI65NL));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT5V_U2_512));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT4V_U2_512));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT2V));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT25V2));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT3V2));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT35V2));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT175V));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIT1V));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AI8H));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_S4G64));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIF25_V3));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIF25_V3_128));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIF35_V3));
    CHECK(llama_type_is_trellis_or_ampint(GGML_TYPE_AIF35_V3_128));

    // Pure type classifier: scalar / float / scale types -> false
    CHECK(!llama_type_is_trellis_or_ampint(GGML_TYPE_F32));
    CHECK(!llama_type_is_trellis_or_ampint(GGML_TYPE_F16));
    CHECK(!llama_type_is_trellis_or_ampint(GGML_TYPE_BF16));
    CHECK(!llama_type_is_trellis_or_ampint(GGML_TYPE_Q4_K));
    CHECK(!llama_type_is_trellis_or_ampint(GGML_TYPE_IQ2_XS));
    CHECK(!llama_type_is_trellis_or_ampint(GGML_TYPE_NVFP4));
    CHECK(!llama_type_is_trellis_or_ampint(GGML_TYPE_MXFP4));
    CHECK(!llama_type_is_trellis_or_ampint(GGML_TYPE_Q8_0));
    CHECK(!llama_type_is_trellis_or_ampint(GGML_TYPE_F8_E4M3));
    CHECK(!llama_type_is_trellis_or_ampint(GGML_TYPE_F8_E8M0));

    // (a) Full-precision F16 / BF16 trunk -> no warn
    CHECK(!check_synthetic_model({
        { "token_embd.weight",      GGML_TYPE_F16 },
        { "blk.0.attn_q.weight",    GGML_TYPE_F16 },
        { "blk.0.ffn_down.weight",  GGML_TYPE_BF16 },
        { "output.weight",          GGML_TYPE_F16 },
    }));

    // (b) AmpInteger trunk + Q8_0 embd/output -> no warn
    CHECK(!check_synthetic_model({
        { "token_embd.weight",      GGML_TYPE_Q8_0 },
        { "output.weight",          GGML_TYPE_Q8_0 },
        { "blk.0.attn_q.weight",    GGML_TYPE_AI8H },
        { "blk.0.ffn_gate.weight",  GGML_TYPE_AIT4_U2_512 },
        { "blk.0.ffn_down.weight",  GGML_TYPE_Q8_0 }, // mixed Q8_0 layer OK if trunk has AmpInteger
    }));

    // (c) EXL3 trunk + Q8_0 embd/output -> no warn
    CHECK(!check_synthetic_model({
        { "token_embd.weight",      GGML_TYPE_Q8_0 },
        { "output.weight",          GGML_TYPE_Q8_0 },
        { "blk.0.attn_q.weight",    GGML_TYPE_EXL3_4 },
        { "blk.0.ffn_up.weight",    GGML_TYPE_EXL3B_3 },
    }));

    // (d) Scalar quantized trunks (Q4_K, IQ2_XS, NVFP4, Q8_0) -> warns
    for (enum ggml_type scalar_t : { GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XS, GGML_TYPE_NVFP4, GGML_TYPE_Q8_0 }) {
        CHECK(check_synthetic_model({
            { "token_embd.weight",     GGML_TYPE_Q8_0 },
            { "output.weight",         GGML_TYPE_Q8_0 },
            { "blk.0.attn_norm.weight", GGML_TYPE_F32 },
            { "blk.0.attn_q.weight",   scalar_t },
            { "blk.0.ffn_down.weight", scalar_t },
        }));
    }

    // Only non-trunk Q8_0 (no quantized blk.* tensors) -> no warn
    CHECK(!check_synthetic_model({
        { "token_embd.weight",     GGML_TYPE_Q8_0 },
        { "output.weight",         GGML_TYPE_Q8_0 },
        { "blk.0.attn_q.weight",   GGML_TYPE_BF16 },
    }));

    if (g_fail != 0) {
        std::fprintf(stderr, "test-scalar-quant-warn: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("test-scalar-quant-warn: ALL CHECKS PASSED\n");
    return 0;
}
