#pragma once

// [DFLASH2-BIDIR-WAVE] Standalone sm_86 kernel module for multi-user DFlash-2
// bidirectional attention (occupancy-aware 1-wave split-K fill), bit-identical
// split-half combine+gate+quantize (grid=(m_pad, 2), no cooperative grid sync),
// and TOK=40/48 persistent s8 Tensor-Core tile kernels.
//
// NOTE: These kernels are standalone sm_86 building blocks ready to wire into a
// DFlash-2 ring-KV backend path; they are not yet routed inside ggml_flash_attn_ext.
//
// Kill switches (respect LLAMA_DEFAULTS=legacy):
//   LLAMA_DFLASH_ONEWAVE=0   -> disable occupancy-aware 1-wave split-K fill (use legacy 4-split)
//   GGML_COMBINE_SPLIT2=0|1  -> toggle split-half combine_gate (default follows RTX 3090 measurement)

#include <cstdint>

struct CUstream_st;
typedef struct CUstream_st * dfw_stream_t;

// Architecture constants matching DFlash-2 draft attention (32 Q / 8 KV / d=128).
constexpr int DFW_N_HEAD    = 32;
constexpr int DFW_N_HEAD_KV = 8;
constexpr int DFW_HEAD_DIM  = 128;
constexpr int DFW_Q_DIM     = DFW_N_HEAD * DFW_HEAD_DIM;       // 4096
constexpr int DFW_KV_DIM    = DFW_N_HEAD_KV * DFW_HEAD_DIM;    // 1024
constexpr int DFW_QKV_DIM   = DFW_Q_DIM + 2 * DFW_KV_DIM;      // 6144
constexpr int DFW_N_GROUPS  = DFW_Q_DIM / 256;                 // 16
constexpr int DFW_MAX_PARTS = 10;

// Persistent sm_86 tile configurations (shared-memory cap 101,376 B = 99 KiB).
enum dfw_tile_shape : int {
    DFW_TILE_256x16  = 16,
    DFW_TILE_256x32  = 32,
    DFW_TILE_256x40  = 40,
    DFW_TILE_128x40  = 340,
    DFW_TILE_256x48  = 48,
    DFW_TILE_128x48  = 348,
    DFW_TILE_128x64  = 64,
    DFW_TILE_256x64  = 164,
};

// Output mode for bidirectional attention composition.
enum dfw_bidir_out_mode : int {
    DFW_OUT_FINAL_FP16 = 0, // direct fp16 if n_parts==1, else write partials + run combine->fp16
    DFW_OUT_PARTIALS   = 1, // always write part_o/part_l, skip standalone combine (feed combine_gate_quant once)
};

// Runtime switches (respect LLAMA_DEFAULTS=legacy).
bool ggml_cuda_dflash_onewave_enabled();
bool ggml_cuda_combine_split2_enabled();

// Telemetry counters (incremented only after validation & successful launch).
uint64_t ggml_cuda_dflash_onewave_fire_count();
uint64_t ggml_cuda_combine_split2_fire_count();

// Occupancy-aware 1-wave split-K planner:
//   target_pairs = max(1, (sms * blocks_per_sm) / max(1, n_kv_heads))
//   n_parts      = clamp(target_pairs / max(1, batch_size), 1, max_parts)
// On an 82-SM RTX 3090 (blocks_per_sm=4, n_kv_heads=8): target_pairs=41, so
//   B=1..4 -> 10, B=5 -> 8, B=6 -> 6, B=7 -> 5, B=8 -> 5 (320 CTAs <= 328/wave).
// (Passing blocks_per_sm=1 reproduces the naive 1-CTA/SM formula where B=8 -> 1.)
int ggml_cuda_dflash_onewave_n_parts(
        int sms,
        int n_kv_heads,
        int batch_size,
        int max_parts     = DFW_MAX_PARTS,
        int blocks_per_sm = 1);

// Legacy fixed 4-split count (used when LLAMA_DFLASH_ONEWAVE=0).
int ggml_cuda_dflash_legacy_n_parts(
        int batch_size,
        int max_parts = DFW_MAX_PARTS);

// Tile selector for M=1..64 persistent decode GEMM.
int ggml_cuda_dflash_pick_tile_shape(int M, bool wide_ffn, bool allow_tok40 = true);

// Query current device SM count and active blocks/SM for bidir_attn (cached per device).
int ggml_cuda_dflash_device_sm_count();
int ggml_cuda_dflash_device_active_blocks();

// Extended bidirectional Tensor-Core Flash Attention supporting composition mode.
// When output_mode == DFW_OUT_PARTIALS: part_o and part_l are ALWAYS written (even for
// n_parts == 1) and the standalone combine kernel is skipped so combine_gate_quant
// consumes partials exactly once with zero duplicate combine work and no stale reads.
// Requires ring_cap >= swa_window - block_len to prevent silent ring aliasing.
// When n_parts_override <= 0 (auto), part_o/part_l MUST be sized for DFW_MAX_PARTS
// (up to 10 splits, vs 4 in legacy mode) unless DFW_OUT_FINAL_FP16 with n_parts == 1.
// Returns chosen n_parts (>= 1) on success, or <= 0 on invalid args / CUDA error / pre-Ampere GPU.
int ggml_cuda_dflash_bidir_attn_ex(
        const void *    qkv,
        const void *    ring_k,
        const void *    ring_v,
        const int32_t * slot_a,
        const int32_t * ctx_len_a,
        const int32_t * ctx_beg_a,
        float *         part_o,
        float *         part_l,
        void *          out,
        int             M,
        int             block_len,
        int             n_layer,
        int             il,
        int             ring_cap,
        int             swa_window,
        float           kq_scale,
        int             n_parts_override,
        int             output_mode,
        dfw_stream_t    stream);

// Convenience wrapper calling output_mode == DFW_OUT_FINAL_FP16.
int ggml_cuda_dflash_bidir_attn(
        const void *    qkv,
        const void *    ring_k,
        const void *    ring_v,
        const int32_t * slot_a,
        const int32_t * ctx_len_a,
        const int32_t * ctx_beg_a,
        float *         part_o,
        float *         part_l,
        void *          out,
        int             M,
        int             block_len,
        int             n_layer,
        int             il,
        int             ring_cap,
        int             swa_window,
        float           kq_scale,
        int             n_parts_override,
        dfw_stream_t    stream);

// Bit-identical combine + sigmoid gate + s8 tensor-core pack (16 groups x 256 = 4096 dims).
// `split2_mode`: -1 = auto (env GGML_COMBINE_SPLIT2 && M > 1 && 32 <= m_pad <= 64),
//                 0 = force unsplit grid=(m_pad),
//                 1 = force split-half grid=(m_pad, 2) (requires M > 1 && m_pad >= 2).
// Requires gate_offset >= 0, 4-half alignment on gate_offset/gate_stride, and 16B alignment on part_o/xq.
// Returns 0 on success, non-zero on invalid args / CUDA error.
int ggml_cuda_dflash_combine_gate_quant(
        const float * part_o,
        const float * part_l,
        const void *  gate_src,
        int           gate_stride,
        int           gate_offset,
        void *        xq,
        float *       xs,
        float *       sx,
        void *        lora_x_out,
        int           M,
        int           m_pad,
        int           n_splits,
        int           split2_mode,
        dfw_stream_t  stream);

// Launch standalone s8xs8 -> s32 mma.sync.aligned.m16n8k32 persistent tile GEMM
// for TOK=40 (<8,1,2,5,8> 256x40 NS=8, <8,1,1,5,8> 128x40 NS=8) and
// TOK=48 (<4,2,4,3,5> 256x48 NS=5, <4,2,2,3,8> 128x48 NS=8).
// Per-device cudaFuncSetAttribute sets sm_86 dynamic SMEM (>48 KiB) on each GPU.
// Returns 0 on success, non-zero on invalid args / CUDA error.
int ggml_cuda_dflash_gemm_s8tc_tile(
        const int8_t * w_s8,
        const float *  sw,
        const void *   xq,
        const float *  sx,
        float *        y_out,
        int            M,
        int            m_pad,
        int            rows,
        int            cols,
        int            shape_tok,
        dfw_stream_t   stream);
