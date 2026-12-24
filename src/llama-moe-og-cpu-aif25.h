#pragma once

#include <cstddef>
#include <cstdint>

// AIF25_V3 16-row slab dot for the host expert pool. Bit-identical to the scalar reference in
// llama-moe-og-cpu-split.cpp: same integer dot per 128-column chunk, same float fold order.

enum llama_moe_og_cs_isa {
    LLAMA_MOE_OG_CS_ISA_REF = 0, // keep the previous kernel
    LLAMA_MOE_OG_CS_ISA_AVX2,
    LLAMA_MOE_OG_CS_ISA_AVX512,  // needs VBMI + VNNI
};

bool llama_moe_og_cs_aif25_has(llama_moe_og_cs_isa isa); // usable on this CPU
llama_moe_og_cs_isa llama_moe_og_cs_aif25_pick();        // best usable; GGML_MOE_CPU_SPLIT_AIF25_ISA=ref|avx2|avx512 overrides
const char * llama_moe_og_cs_aif25_isa_name(llama_moe_og_cs_isa isa);

// span: 256 or 128. xq: 128 bytes per chunk in the pool's packed order; xd, xs: one float per chunk.
// os[t] receives 16 floats. nt: 1..4. isa must be AVX2 or AVX512 and usable.
void llama_moe_og_cs_aif25_dot(
        llama_moe_og_cs_isa isa, int span, const uint8_t * slab, int64_t K, int nt,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * os, bool skip_zero);
