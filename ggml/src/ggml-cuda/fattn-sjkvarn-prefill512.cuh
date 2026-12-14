#pragma once
// [SJPF512] D 512 SJ-KVaRN 4/4 prefill expand-once route (fattn-sjkvarn-prefill512.cu), default ON (LLAMA_SJ_PF512=0 = off)
#include "common.cuh"

bool   ggml_cuda_sj_pf512_enabled();
// bytes behind dst for the f16 K/V (+ group output) scratch; 0 when the route does not apply
size_t ggml_cuda_flash_attn_ext_sj_pf512_alloc_size(int device, const ggml_tensor * dst);
// runs the node and returns true when the route applies
bool   ggml_cuda_flash_attn_ext_sj_pf512(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
