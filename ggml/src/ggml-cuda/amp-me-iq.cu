// The selected experts of 1 to 8 tokens (amp-me.cuh) with weights of 2, 3 and 4 bits: IQ2, IQ3, IQ4_XS, IQ4_NL, Q2_K and Q3_K.
// Their rows are short in bytes, and the codebook types copy their table into shared memory, so several rows of one expert share a block.
#include "amp-me-kernel.cuh"
#include "amp-me.cuh"
#include "amp-mew.cuh"

#include <cstdlib>

template <typename C> // amp-me-iq-*.cu
void amp_me_iq(const amp_me_args & a, uint32_t tokens, int gate_rows, ggml_glu_op glu_op, float glu_limit, cudaStream_t stream);

// GGML_CUDA_AMP_ME_IQ, off until measured: 1 one token, 2 two to eight tokens
// GGML_CUDA_AMP_ME_IQ_ROWS: rows per block of products with a gate, 2 (default), 4 or 8
static int amp_me_iq_env(const char * name, const int def) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : def;
}

bool ggml_cuda_amp_me_iq_takes(const ggml_type type, const int64_t tokens) {
    static const int bits = amp_me_iq_env("GGML_CUDA_AMP_ME_IQ", 0);
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K: return tokens > GGML_CUDA_AMP_ME_TOKENS ? ggml_cuda_amp_mew() != 0 : (bits & (tokens > 1 ? 2 : 1)) != 0;
        default:             return false;
    }
}

void ggml_cuda_amp_me_iq_launch(const ggml_type type, const amp_me_args & a, const int64_t tokens, const ggml_glu_op glu_op, const float glu_limit, cudaStream_t stream) {
    static const int gate_rows = amp_me_iq_env("GGML_CUDA_AMP_ME_IQ_ROWS", 2);
    switch (type) {
        case GGML_TYPE_IQ2_XXS: amp_me_iq<amp_iq2_xxs>(a, tokens, gate_rows, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ2_XS:  amp_me_iq<amp_iq2_xs>(a, tokens, gate_rows, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ2_S:   amp_me_iq<amp_iq2_s>(a, tokens, gate_rows, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ3_XXS: amp_me_iq<amp_iq3_xxs>(a, tokens, gate_rows, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ3_S:   amp_me_iq<amp_iq3_s>(a, tokens, gate_rows, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ4_XS:  amp_me_iq<amp_iq4_xs>(a, tokens, gate_rows, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ4_NL:  amp_me_iq<amp_iq4_nl>(a, tokens, gate_rows, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q2_K:    amp_me_iq<amp_q2_k>(a, tokens, gate_rows, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q3_K:    amp_me_iq<amp_q3_k>(a, tokens, gate_rows, glu_op, glu_limit, stream); break;
        default: GGML_ABORT("amp-me-iq: unsupported weight type");
    }
}
