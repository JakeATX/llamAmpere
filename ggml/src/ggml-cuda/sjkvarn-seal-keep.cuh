#pragma once

// Mixed-precision SJ-KVaRN seal (SEALTOP5, phase 1 quality-only emulation):
// keeps top-P% K rows per sealed group as exact TQ6_0 copies in a side buffer
// and substitutes them during FlashAttention without changing the 4-bit body layout.

#include "common.cuh"

// True when LLAMA_SJKVARN_SEAL_KEEP_EMU=1. Validates LLAMA_SJKVARN_SEAL_KEEP_EMU and
// LLAMA_SJKVARN_SEAL_KEEP_PCT (aborts on invalid values or PCT > 0 without EMU=1).
// When EMU=0 and PCT=0 (default off), LLAMA_SJKVARN_SEAL_KEEP_SCORE is not parsed.
bool ggml_cuda_sj_kvarn_seal_keep_emu_enabled();

// Buffer lifecycle hooks: bind side-buffer allocations to the owning body buffer so
// freeing, clearing, or host-writing a body buffer retires/invalidates its side buffers
// after device synchronization without leaking VRAM or exposing stale TQ6 keys.
void ggml_cuda_sj_kvarn_seal_keep_on_buffer_free(ggml_backend_buffer_t buffer);
void ggml_cuda_sj_kvarn_seal_keep_on_buffer_clear(ggml_backend_buffer_t buffer);
void ggml_cuda_sj_kvarn_seal_keep_on_tensor_write(const ggml_tensor * tensor, size_t offset, size_t size);

// Called from sj_kvarn_seal_impl immediately after the 4-bit body seal when EMU=1.
// Computes per-row K outlier scores, selects top k_keep rows per record, and stores
// exact block_tq6_0 copies in the side buffer bound to (ctx.device, owner_buf, body_ptr).
void ggml_cuda_sj_kvarn_seal_keep_on_seal(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        const ggml_tensor * k,
        const ggml_tensor * desc,
        int D,
        int G,
        int hkv,
        int n_groups,
        size_t rec_bytes);

// Bytes behind dst for the phase-1 expand-and-substitute F16 K/V (+ group output) scratch;
// returns 0 when EMU=0 or the node is not an eligible SJ-KVaRN 4/4 scalar node.
size_t ggml_cuda_flash_attn_ext_sj_kvarn_seal_keep_emu_alloc_size(int device, const ggml_tensor * dst);

// Runs the phase-1 expand-and-substitute FA path when EMU=1 and returns true;
// returns false immediately when EMU=0.
bool ggml_cuda_flash_attn_ext_sj_kvarn_seal_keep_emu(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
