#pragma once
// The result of a prompt's attention often has one reader, the mat-mul of the output projection, and that wants 8-bit rows. The launch that would
// write the F32 rows then writes those instead, the same bytes the quantizer makes of the F32 rows: no quantize launch, no F32 rows written and
// read back. The caller asks for it on its thread, runs the attention, looks whether all of it was written that way, and runs the mat-mul.
// GGML_CUDA_AMP_FA_ACT=1 turns it on, default 0: F32 rows, then the quantizer.
#include "common.cuh"
#include "pf-q8-emit.cuh"

struct ggml_cuda_fa_act_want {
    const char * dst  = nullptr; // F32 result, rows of K values without a gap
    int64_t      K    = 0;
    int64_t      rows = 0;
    amp_fa_act   act  = {};
    int64_t      done = 0;       // values written as 8-bit rows so far, those are not in dst
};

bool ggml_cuda_fa_act_on();
void ggml_cuda_fa_act_ask(ggml_cuda_fa_act_want * want); // nullptr: nothing is asked for

// For a launch that writes `heads` heads of D values of `rows` rows at dst: where it has to write 8-bit rows (they count as written from here on), or y = nullptr
amp_fa_act ggml_cuda_fa_act_part(const void * dst, int64_t D, int64_t heads, int64_t rows, size_t nb_head, size_t nb_row);
