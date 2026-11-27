#pragma once

#include "common.cuh"

// Compact GQA-6 INT8 IMMA 100K SJ-KVaRN 4/4 decode attention for sm_86:
//   - Packs 6*n_q (query, head) pairs into ceil(6*n_q/8) warps (3..6 warps for n_q=4..8)
//   - INT8 Tensor Core K (imma m16n8k32 u8.s8, 4x SM 8.6 TC throughput) & V (imma m16n8k16 u8.u8)
//   - NSTAGE=3 single-barrier-per-strip ring; mode 1 = plain cp.async.cg, mode 2 = L2::evict_first
//   - Targets <= 168 regs (3 CTAs/SM = 12 warps/SM at n_q=5, 0 stack spills)
// Opt-in via GGML_SJKVARN_COMPACT_IMMA=1 (plain) or 2 (evict-first); default 0 = off.
bool ggml_cuda_fattn_sj_kvarn_compact_imma_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool rot);
