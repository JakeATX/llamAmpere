#pragma once

#include "common.cuh"
#include "ggml-inksjd128.h"

// INKPREFILL: 4/4 SJ-KVaRN prefill of a GGML_INK_SJ_D128-marked node (packed D128 heads) as D 128 attention. False = not
// taken (the caller runs its own route). GGML_CUDA_INK_SJ_D128=0 = never taken.
// raw: nothing of dst or its queries is touched, the queries come from amp-sjp.cu's launch and the result leaves through the other one
struct ggml_cuda_amp_sjp_run;
bool ggml_cuda_ink_sj_d128_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_amp_sjp_run * raw = nullptr);
