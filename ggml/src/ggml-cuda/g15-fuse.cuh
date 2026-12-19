#pragma once
// Technique and code adapted from alesha-pro (MIT), Muse Glimmer 1.5 sm_86 engine
// (residual add + norm + int8 quant of norm_quant_sm86.cu; gated activation + quant of its activate kernel).
//
// MIT License
//
// Copyright (c) 2026 alesha-pro
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "common.cuh"
#include <cstdlib>

// [G15FUSE] LLAMA_G15_FUSE=1 (default off). Three fusions for the sandwich-norm dense decoder graph (Muse Glimmer):
//  1. RMS_NORM, MUL(post), ADD(residual), RMS_NORM, MUL(gain) in one launch (the residual stream gets written once, the
//     normed activation optionally also as q8_1 for the first MMVQ consumer). Bit-identical to the unfused run of the
//     default fused path (rms_norm_fused_add + rms_norm_mul / add_rms_norm_mul): same block size, same reduction order.
//  2. GLU(SWIGLU, split) that also writes the q8_1 activation of its down MUL_MAT (the quantize launch goes away).
//  3. UNARY(SIGMOID/SILU) + MUL that also writes the q8_1 activation of its MUL_MAT consumer (attention output gate).
static inline bool ggml_cuda_g15_fuse_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_G15_FUSE");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

// n0 RMS_NORM(x), n1 MUL(n0, post), n2 ADD(n1, res), n3 RMS_NORM(n2), n4 MUL(n3, gain). Supported shapes are checked by
// ggml_cuda_g15_sandwich_ok. q8 (may be null): the q8_1 buffer of n4 for weights of q8_type (IQ4_XS: swizzled layout).
bool ggml_cuda_g15_sandwich_ok(const ggml_tensor * n0, const ggml_tensor * n1, const ggml_tensor * n2,
                               const ggml_tensor * n3, const ggml_tensor * n4);
void ggml_cuda_g15_sandwich(ggml_backend_cuda_context & ctx, ggml_tensor * n0, ggml_tensor * n1, ggml_tensor * n2,
                            ggml_tensor * n3, ggml_tensor * n4, void * q8, ggml_type q8_type);

// out = silu(a)*b (mode 0, GLU swiglu split / UNARY silu + MUL) or sigmoid(a)*b (mode 1), f32, contiguous, same shape;
// also writes out as q8_1 into q8 (not null).
bool ggml_cuda_g15_ew_ok(const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * out);
void ggml_cuda_g15_ew_q8(ggml_backend_cuda_context & ctx, int mode, const ggml_tensor * a, const ggml_tensor * b,
                         ggml_tensor * out, void * q8, ggml_type q8_type);
