#pragma once

#include "common.cuh"

// [Q4F-Q8P-GLU] Opt-in Ampere 0-ULP bit-exact fused planar Q8_0 gate + up + SwiGLU kernel for T = 2..8 (and T = 9..32 via balanced <=8-col slices)
// (GGML_CUDA_Q4F_Q8P_GLU=1, default off):
//   - Fuses { MUL_MAT(w_gate_planar, x), MUL_MAT(w_up_planar, x), GGML_OP_GLU(SWIGLU) } into 1 launch.
//   - Shares x loads across gate and up via q8p_step_rows<2, T> (exact k_q8p_mmv FMA & butterfly order).
//   - Zero scratch, zero SMEM, zero shared cache -> 100% safe on both Stream 0 and [VSHX] Stream 1.

bool    ggml_cuda_q4f_q8p_glu_enabled();
int64_t ggml_cuda_q4f_q8p_glu_count();

bool ggml_cuda_q4f_q8p_glu_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate,
        const ggml_tensor * w_up,
        const ggml_tensor * src1,
        ggml_tensor * dst);
