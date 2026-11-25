#pragma once
#include "common.cuh"

// [PFGAP-U3] dense (non-routed) quantized prompt matmuls on bf16 tensor cores with FP32 accumulate.
// On cards whose FP32-accumulate tensor rate equals the FP16-accumulate rate, dequantizing the weight to bf16 and
// running cuBLAS beats int8 MMQ at large token counts. Detected per device when the backend starts.
// GGML_CUDA_DENSE_TC=0 off, =1 on without detection, =-1 detect, unset = off. GGML_CUDA_DENSE_TC_MIN = token floor (4096).
void ggml_cuda_dense_tc_detect(int device);
// true when a dense matmul of this weight type with ne11 tokens on the current device should take the bf16 path
bool ggml_cuda_dense_tc_wants(ggml_type type, int64_t ne11);

// [U0] GGML_CUDA_TC_RATE_PROBE=1 (default off; =2 forces a failed probe as a negative control): at backend start, time fp16/bf16 FP32-accumulate tensor math against
// fp16 FP16-accumulate and log whether the card runs it at full rate (an unlocked GeForce GA102) or half rate.
void ggml_cuda_tc_rate_detect(int device);
// -1 = not probed or the probe failed; else bit 0 = fp16-in FP32-acc at full rate, bit 1 = bf16-in FP32-acc at full rate
int ggml_cuda_tc_rate_full(int device);
