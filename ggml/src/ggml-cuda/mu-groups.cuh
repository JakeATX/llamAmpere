#pragma once

#include <cstdint>

// [MU-GROUPS] GGML_CUDA_MU_GROUPS (default 0 = off, nothing below runs): a decode batch of 9..32 rows (several slots,
// each verifying a few draft rows) is past the 2..8-row forms of the dense Q8_0 / LM head, router and expert kernels.
// With the env on, those ops run as several launches of the existing 2..8-row kernels, one per row group, so every row
// gets the result the same kernel gives it in a one-slot batch of that width (rows do not interact in these ops).
//   1 = one group per sequence when the batch is S sequences x R rows (R = 2..8; S from the llama context), else as 2
//   2 = ceil(T/8) groups of near-equal width
// GGML_CUDA_MU_GROUPS covers target-model graphs only. Draft-model graphs (DSpark / DSpine draft decode and feature
// write, e.g. the draft LM head at walk x slots columns) have their own switch with the same values:
// GGML_CUDA_MU_GROUPS_DRAFT (default 0 = off).
#define GGML_CUDA_MU_GROUPS_MAX_ROWS 32

// number of row groups for a T-row op in the graph being computed: 0 = not grouped (the graph kind's env is off, or T
// outside 9..32). The answer for a given T never depends on the sequence hint, only the widths do.
int ggml_cuda_mu_group_count(int64_t T);

// width of group s of n (from ggml_cuda_mu_group_count); widths sum to T, each is 2..8
static inline int ggml_cuda_mu_group_width(const int64_t T, const int n, const int s) {
    return (int) (T / n) + (s < (int) (T % n) ? 1 : 0);
}
