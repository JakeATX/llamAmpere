// fork DEFPATH: per-arch best-config reference, boot-time apply and engaged-path report (see arch-defaults.h)

#include "arch-defaults.h"
#include "preset-auto.h"
#include "../src/llama-ext.h"
#include "../ggml/src/ggml-backend-moe-cache.h"

#include "common.h"
#include "ggml-defaults.h"
#include "log.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "g15-q4u-scan.h"
#include "spec-pipestop.h"
#include "speculative.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

using json = nlohmann::ordered_json;

// The table. Machine-readable: scripts/defpath/defpath_gate.py extracts the text between the ARCHJSON markers.
// Per row:
//   arch            general.architecture values the row covers
//   ub              24 GB-class auto ub ceiling (UBDEFAULT), needs_ctx: only when -c is given, batch_24g: -b (0 = rule)
//   lean_prompt     per card class ("24g" = smallest used GPU >= 23,552 MiB, "small" = below): on | off | auto
//                   (auto = llama-context's free-MiB rule: MoE + < 14,336 MiB free after the weights)
//   kv              the proven trunk KV pair (report only: the engine's own arch default sets it)
//   spec            drafter beside the model, applied by spec-defaults.cpp when no drafting was chosen
//                   (model = the published file name, model_alt = older names of the same file, tried in order)
//                   preset rows: kill_env=0 keeps the preset's own drafter; with "opt_in": true the row runs only
//                   when kill_env=1 (unset = the preset's own drafter)
//                   spec.env: values set when unset, only while this row's drafter is the one that runs
//                   (spec.env_kill=0 skips them all; each one =0 is its own kill switch)
//   env_on          engine switches that are ON by default (unset = on, "off" value = the kill switch); report only
//   apply_env       values the table sets when unset (before the model load)
//   watch           flags that are OFF by default and still under gate (report only)
//   best            best config per card class for the gate: preset + extra args/env, the evidence and the file
//   shape           layers (block_count - nextn_predict_layers) and embedding size of the model the row was measured on;
//                   --preset auto refuses a file of the same architecture name with another shape (report: not used)
// Split across < 12 KB raw string chunks to stay well under MSVC's 16,380-byte literal limit (C2026).
static const char * const k_arch_defaults_json_parts[] = {
R"ARCHJSON(
{
  "version": "2026-11-27.1",
  "protocol": {"chat": true, "temp": 1.0, "npred": 5120, "fill": 100000, "seeds": 6, "order": "ABBA",
               "fail_if_default_slower_pct": 1.0},
  "base": [
    {"env": "GGML_CUDA_Q4P_EW", "value": "1", "why": "0-ULP by the kernel's own gate; matches by type and shape"},
    {"env": "GGML_CUDA_Q4P_GDNR", "value": "1", "why": "0-ULP by the kernel's own gate; matches by type and shape"},
    {"env": "GGML_CUDA_GDN_REC_SIDE", "value": "1", "why": "0-ULP by the kernel's own gate; matches by type and shape"},
    {"env": "GGML_CUDA_Q4P_HC", "value": "1", "why": "not bit-identical: Q8_0 mixes round activations to 15 bits per 32 values, the unfused products to 8 bits above 8 rows; GGML_CUDA_Q4_HC_WIDE=0 keeps 9..32 rows unfused; matches by type and shape"},
    {"env": "GGML_CUDA_Q4P_HC_EXACT", "value": "1", "why": "0-ULP for Q6_K up weights at 2..8 rows, no effect on Q8_0 up weights; matches by type and shape"},
    {"env": "GGML_CUDA_Q4F_Q8P_MMGV24", "value": "1", "why": "0-ULP by the kernel's own gate; matches by type and shape"},
    {"env": "GGML_CUDA_Q4F_DGROUP_M4", "value": "1", "why": "0-ULP by the kernel's own gate; matches by type and shape"},
    {"env": "GGML_CUDA_Q4F_AI5_K2048", "value": "1", "why": "0-ULP by the kernel's own gate; matches by type and shape"},
    {"env": "GGML_CUDA_Q4_AI4_FAST", "value": "1", "why": "0-ULP by the kernel's own gate; matches by type and shape"},
    {"env": "GGML_CUDA_Q4_AI65_GLU", "value": "1", "why": "0-ULP by the kernel's own gate; matches by type and shape"},
    {"env": "GGML_CUDA_Q4_GDNG_BF16", "value": "1", "why": "0-ULP by the kernel's own gate; matches by type and shape"},
    {"env": "GGML_CUDA_Q4P_GDNR_COLS", "value": "2", "why": "state tiling of GGML_CUDA_Q4P_GDNR"},
    {"env": "GGML_CUDA_P35_HC_DOWN", "value": "3", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape"},
    {"env": "GGML_CUDA_SMALLGEMV", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape"},
    {"env": "GGML_CUDA_VGEMV_EXP", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape"},
    {"env": "GGML_CUDA_P35_AI65PF", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape"},
    {"env": "GGML_CUDA_Q4_ATTN_OUT_PREP", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape"},
    {"env": "GGML_CUDA_NANO_HC_FUSE", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape", "single_card": true, "no_tsplit": true},
    {"env": "GGML_CUDA_NANO_HC_FUSE_EXT", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape", "single_card": true, "no_tsplit": true},
    {"env": "GGML_CUDA_NANO_BUCKET_REMAP", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape", "single_card": true, "no_tsplit": true},
    {"env": "GGML_CUDA_NANO_RELU_SQR_PREP", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape", "single_card": true, "no_tsplit": true},
    {"env": "GGML_CUDA_NANO_SMQA_MERGE", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape", "single_card": true, "no_tsplit": true},
    {"env": "GGML_CUDA_NANO_SMQA_SORT", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape", "single_card": true, "no_tsplit": true},
    {"env": "GGML_CUDA_NANO_TOPK_SORT", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape", "single_card": true, "no_tsplit": true},
    {"env": "GGML_CUDA_AI_FUSE_GLU", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape"},
    {"env": "LLAMA_G15_FUSE", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape"},
    {"env": "LLAMA_KQ_POSMASK", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape"},
    {"env": "LLAMA_NK_DEV_MASK", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape"},
    {"env": "LLAMA_P35_RBAN", "value": "1", "why": "bit-identical to the unfused or stock path; matches by graph pattern, type and shape"},
    {"env": "GGML_CUDA_Q4_AI4_MOE_GLU", "value": "1", "why": "two AI+ expert MUL_MAT_ID + SWIGLU in one launch; matches by graph pattern, type and shape; same-text / KL not run off qwen4exp", "no_tsplit": true},
    {"env": "GGML_CUDA_Q4F_MOEGLU_FAST", "value": "1", "why": "the K=2048 kernel inside GGML_CUDA_Q4_AI4_MOE_GLU (inert without it); kernel header: 0-ULP against it", "no_tsplit": true},
    {"env": "GGML_CUDA_ROUTERGATE", "value": "1", "why": "router MUL_MAT + shared-expert gate row in one launch, K=2048, T<=4; matches by graph, type and shape; header: 0-ULP", "no_tsplit": true},
    {"env": "GGML_CUDA_Q4_HC_AIPREP", "value": "1", "why": "hyper-connection up also writes the int8 input of its AI+ consumer; matches by op, type and shape; same-text / KL not run off qwen4exp", "no_tsplit": true},
    {"env": "GGML_CUDA_Q4P_MU", "value": "1", "why": "range-aware multi-user lightning indexer and top-k (128x4 queries, [lo,hi) mask); header: bit-identical per user", "needs": ["sparse_index"], "no_tsplit": true, "small_skip": true},
    {"env": "GGML_CUDA_Q4P_MU_TOPK", "value": "0", "with": "GGML_CUDA_Q4P_MU", "why": "leaves out the range top-k of Q4P_MU: it keeps another tie order than the default route", "needs": ["sparse_index"], "no_tsplit": true},
    {"env": "GGML_CUDA_Q4P_MU_VGRAPH", "value": "0", "with": "GGML_CUDA_Q4P_MU", "why": "Q4P_MU from the base adds no per-width verify graphs", "needs": ["sparse_index"], "no_tsplit": true},
    {"env": "GGML_CUDA_Q4P_MU_LID_FAST", "value": "1", "why": "faster F16 kernel inside GGML_CUDA_Q4P_MU; rounding-level differences only", "needs": ["sparse_index"], "no_tsplit": true, "small_skip": true},
    {"env": "GGML_CUDA_Q4_QSA_TOPK_SPLIT", "value": "1", "why": "split top-k for wide indexer rows, bit-exact against GGML_CUDA_TOPK_AMPERE=1 and inert without it (the base never sets that: it changes tie order)", "needs": ["sparse_index"], "no_tsplit": true},
    {"env": "LLAMA_NK_KV_PAD", "value": "4096", "why": "coarser n_kv padding step, fewer graph rebuilds; padded cells are masked (rounding only)", "single_slot": true, "no_tsplit": true, "not": ["window"]},
    {"env": "LLAMA_NK_KV_PAD_MIN", "value": "0", "with": "LLAMA_NK_KV_PAD", "why": "the step of LLAMA_NK_KV_PAD from the first decode step", "single_slot": true, "no_tsplit": true, "not": ["window"]},
    {"env": "GGML_CUDA_CONCAT_TILE", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "no_tsplit": true, "unrowed_only": true},
    {"env": "GGML_CUDA_NORM_CAST", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "no_tsplit": true, "unrowed_only": true},
    {"env": "GGML_CUDA_GET_ROWS_NARROW", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "no_tsplit": true, "unrowed_only": true},
    {"env": "GGML_CUDA_LID_EXACT", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "needs": ["sparse_index"], "no_tsplit": true, "unrowed_only": true},
    {"env": "GGML_CUDA_FA_SPARSE_G16", "value": "4", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "needs": ["sparse_index"], "no_tsplit": true, "unrowed_only": true},
    {"env": "LLAMA_QSA_POOL_RANGE", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "needs": ["sparse_index"], "no_tsplit": true, "unrowed_only": true},
    {"env": "LLAMA_QSA_SEL_DIRECT", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "needs": ["sparse_index"], "no_tsplit": true, "unrowed_only": true},
    {"env": "LLAMA_QSA_POOL_COMPACT", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "needs": ["sparse_index"], "no_tsplit": true, "unrowed_only": true},
    {"env": "GGML_CUDA_GDN_R16", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "needs": ["recurrent"], "no_tsplit": true, "unrowed_only": true},
    {"env": "GGML_CUDA_GATED_NORM_SILU", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "needs": ["recurrent"], "no_tsplit": true, "unrowed_only": true},
    {"env": "LLAMA_HC_BF16_ONCE", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "needs": ["hc"], "no_tsplit": true, "unrowed_only": true},
    {"env": "GGML_CUDA_HC_UP_Q8", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "needs": ["hc"], "no_tsplit": true, "unrowed_only": true},
    {"env": "GGML_CUDA_KQ_ROWS", "value": "1", "why": "listed as exact in the by-name Qwen4 runtime table; chosen here by structure; guard not re-read, same-text / KL not run off qwen4exp", "needs": ["moe"], "no_tsplit": true, "unrowed_only": true},
    {"env": "GGML_CUDA_Q4_FA_FIXUP_FAST", "value": "1", "gate": "LLAMA_BASE_FIXUP", "needs": ["d256"], "why": "split-KV attention fixup, 256-wide heads (fattn-common.cuh); kernel header: matches stock bitwise for finite inputs"},
    {"env": "LLAMA_G15_VERIFY_MMA", "value": "1", "gate": "LLAMA_BASE_G15_MMA", "why": "few-row K-quant / IQ matmul at 2..16 columns (g15-verify-mma.cuh); NOT bit-identical, over-bar risk"},
    {"env": "GGML_CUDA_AMP_EVICT_FIRST", "value": "1", "why": "sm_86 cache hints and quantizer, same results", "sm86_only": true},
    {"env": "GGML_CUDA_AMP_L2_SWIZZLE", "value": "1", "why": "sm_86 cache hints and quantizer, same results", "sm86_only": true},
    {"env": "GGML_CUDA_AMP_QPTX", "value": "1", "why": "sm_86 cache hints and quantizer, same results", "sm86_only": true},
)ARCHJSON",
R"ARCHJSON(
    {"env": "LLAMA_DRAFT_LIST_TOKENIZER", "value": "1", "why": "the draft word list and the compact draft head, for an unrowed model without experts and with one built-in draft layer (not measured as base entries)", "needs": ["mtp1"], "not": ["moe"], "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_DRAFT_HEAD_Q4", "value": "1", "why": "the draft word list and the compact draft head, for an unrowed model without experts and with one built-in draft layer (not measured as base entries)", "needs": ["mtp1"], "not": ["moe"], "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_DRAFT_HOT_AI", "value": "1", "why": "the draft word list and the compact draft head, for an unrowed model without experts and with one built-in draft layer (not measured as base entries)", "needs": ["mtp1"], "not": ["moe"], "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "GGML_CUDA_MTP_DRAFT_FAST", "value": "1", "why": "the draft word list and the compact draft head, for an unrowed model without experts and with one built-in draft layer (not measured as base entries)", "needs": ["mtp1"], "not": ["moe"], "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_MTP_DEVICE_FEEDBACK", "value": "1", "why": "the draft word list and the compact draft head, for an unrowed model without experts and with one built-in draft layer (not measured as base entries)", "needs": ["mtp1"], "not": ["moe"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_MTP_PIPELINE", "value": "0", "with": "LLAMA_MTP_DEVICE_FEEDBACK", "why": "the draft word list and the compact draft head, for an unrowed model without experts and with one built-in draft layer (not measured as base entries)", "needs": ["mtp1"], "not": ["moe"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_Q4S_PIPESTOP", "value": "0.25", "why": "depth 4 to 7 with the confidence stop, for an unrowed model without experts and with one built-in draft layer: the values of the dense 27B row", "needs": ["mtp1"], "not": ["moe"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "needs_draft_list": true, "unrowed_only": true, "builtin_head": true, "no_user_min_depth": true},
    {"env": "LLAMA_Q4S_PIPESTOP_SURV", "value": "0.15", "with": "LLAMA_Q4S_PIPESTOP", "why": "depth 4 to 7 with the confidence stop, for an unrowed model without experts and with one built-in draft layer: the values of the dense 27B row", "needs": ["mtp1"], "not": ["moe"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "needs_draft_list": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_Q4S_PIPESTOP_NMIN", "value": "4", "with": "LLAMA_Q4S_PIPESTOP", "why": "depth 4 to 7 with the confidence stop, for an unrowed model without experts and with one built-in draft layer: the values of the dense 27B row", "needs": ["mtp1"], "not": ["moe"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "needs_draft_list": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_Q4S_PIPESTOP_NMAX", "value": "7", "with": "LLAMA_Q4S_PIPESTOP", "why": "depth 4 to 7 with the confidence stop, for an unrowed model without experts and with one built-in draft layer: the values of the dense 27B row", "needs": ["mtp1"], "not": ["moe"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "needs_draft_list": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_Q4S_WIN", "value": "1", "with": "LLAMA_Q4S_PIPESTOP", "why": "depth 4 to 7 with the confidence stop, for an unrowed model without experts and with one built-in draft layer: the values of the dense 27B row", "needs": ["mtp1"], "not": ["moe"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "needs_draft_list": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_TOPK_PLAIN", "value": "0", "with": "LLAMA_Q4S_WIN", "why": "depth 4 to 7 with the confidence stop, for an unrowed model without experts and with one built-in draft layer: the values of the dense 27B row", "needs": ["mtp1"], "not": ["moe"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "needs_draft_list": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_Q4S_DQ", "value": "1", "with": "LLAMA_Q4S_WIN", "why": "depth 4 to 7 with the confidence stop, for an unrowed model without experts and with one built-in draft layer: the values of the dense 27B row", "needs": ["mtp1"], "not": ["moe"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "needs_draft_list": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_Q4S_PIPESTOP", "value": "0.88", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true, "no_user_min_depth": true},
    {"env": "LLAMA_Q4S_PIPESTOP_SURV", "value": "0.70", "with": "LLAMA_Q4S_PIPESTOP", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_Q4S_PIPESTOP_NMIN", "value": "1", "with": "LLAMA_Q4S_PIPESTOP", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_Q4S_PIPESTOP_NMAX", "value": "7", "with": "LLAMA_Q4S_PIPESTOP", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_Q4S_WIN", "value": "1", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_TOPK_PLAIN", "value": "0", "with": "LLAMA_Q4S_WIN", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_Q4S_DQ", "value": "1", "with": "LLAMA_Q4S_WIN", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_MTP_DEVICE_FEEDBACK", "value": "1", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_MTP_PIPELINE", "value": "0", "with": "LLAMA_MTP_DEVICE_FEEDBACK", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_RTB_GDNSNAP", "value": "1", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index", "recurrent"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "GGML_CUDA_MTP_DRAFT_FAST", "value": "1", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "GGML_CUDA_Q4F_MTP_HC", "value": "1", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true},
    {"env": "LLAMA_UB_SMALL_CARD_CAP", "value": "0", "why": "the depth and draft-pass part of the Qwen4 row, for an unrowed model of that shape (not measured as base entries)", "needs": ["mtp1", "moe", "sparse_index"], "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "unrowed_only": true, "builtin_head": true, "max_ctx": 163840, "plain_start": true}
  ],
)ARCHJSON",
R"ARCHJSON(
  "rows": [
    {
      "name": "Inkling 2 Mini",
      "structure": {"keys": ["attention.relative_length", "attn_res.block_size", "expert_count"], "no_keys": ["hyper_connection.count", "ssm.state_size"], "tensors": ["attn_rel"]},
      "arch": ["inkling2", "inkling2_loop"],
      "small_card_auto": true,
      "shape": {"n_layer": 24, "n_embd": 2304},
      "ub": {"ladder": true, "ceiling_24g": 2048, "needs_ctx": true, "batch_24g": 2048,
             "why": "INKUB 12-03: after the BM128W/NK_PF_MM v3/GATE_PP prompt kernels the 3090 Ti 24ink screen had 2048 ahead of 1024 at 32K/100K; ladder steps down when 2048 does not fit. Pre-BM128W UBDEFAULT sweep picked 1024; INKCOMP F262: -b 2048 +3% decode"},
      "lean_prompt": {"24g": "off", "small": "auto",
             "why": "free-MiB rule was tuned on Flash-Next; NQ 24 GB (7,667 MiB free) took it silently. DEFPATH smoke 11-24 3090 300 W, NQ defaults, 16K fill, 5,120-tok chat temp 1, ABBA 2+2: LEAN=0 prefill 1993 vs 1949 (+2.3%), decode 97.9 vs 97.7"},
      "kv": {"type_k": "sjkvarn4", "type_v": "sjkvarn4", "why": "Jake 11-22: Inkling ships SJ-KVaRN 4/4 (LLAMA_INK_KV44 engine default)"},
      "spec": {"type": "draft-dspark", "model": "Inkling-2-Mini-ATX-Drafter-Q8_0.gguf",
               "model_alt": ["Inkling-2-Mini-DSpark-Q8_0-fold.gguf"], "ngl": 99, "ubatch": 64,
               "env_drafter_key": "dflash.dspark.markov_rank",
               "type_k": "f16", "type_v": "f16", "min_gpu_mib": 23552,
               "env": [
                 {"env": "LLAMA_DSPARK_FRNN_DEV", "value": "1", "single_slot": true, "why": "DSpark f_rnn handoff stays on the device: 100K cold prefill +2.31% (6/6 seeds, 24ink, HOME 3090 Ti 350 W, ABBA), replies token-identical, decode flat; LLAMA_DSPARK_FRNN_DEV=0 turns it off"}
               ],
               "env_why": "set only while this row's drafter runs on a 24 GB-class card (min_gpu_mib) at one slot, the case that was measured; a user value, 0 included, wins. LLAMA_DSPARK_SKIP_DEAD_ROWS gives the same gain and does not stack: left off",
               "why": "24ink preset drafter; draft KV F16 explicit (DSJ opt-in measured -3.0% at 100K, 11-22 gate); small cards: drafter -12..-29% at 100K (its VRAM is expert cache)"},
      "parallel": 1,
      "env_on": [
        {"env": "GGML_CUDA_INK_SJ_D128",     "off": "0", "why": "packed D128 SJ-KVaRN FA route"},
        {"env": "LLAMA_INKKV_FAR_PACKED",    "off": "0", "why": "one-bit packed far mask (prompt)"},
        {"env": "LLAMA_INKKV_QPACK",         "off": "0", "why": "packed Q for the INKKV far route"},
        {"env": "GGML_CUDA_INKGLUE",         "off": "0", "why": "fused glue kernels"},
        {"env": "LLAMA_INKLING2_GATE_FUSED", "off": "0", "why": "fused gate"},
        {"env": "LLAMA_DSPARK_FAST_GRAPH",   "off": "0", "why": "DSpark fast draft graph"},
        {"env": "LLAMA_DSPARK_MASK_GPU",     "off": "0", "why": "DSpark mask on the GPU"},
        {"env": "LLAMA_INK_KV44",            "off": "0", "why": "4/4 KV default for Inkling"},
        {"env": "LLAMA_INK_CACHE_LOAN",      "off": "0", "why": "small cards: CACHELOAN +30% decode 10ink"},
        {"env": "LLAMA_DSPARK_MB_DEPTH",     "off": "0", "why": "mb DSpark fixed depth 4 (INKSPEC2)"},
        {"env": "GGML_CUDA_NK_PF_MM",        "off": "0", "why": "NVFP4 MoE prefill GEMM (NEONKERN: HOME 100K ABBA prefill +10.2%, byte-exact)"},
        {"env": "GGML_CUDA_NK_Q8_0_TC",      "off": "0", "why": "Q8_0 MoE tensor-core path (NEONKERN: 100K ABBA -2.77% ms/round, E21 |dKLD| <= 1e-6)"},
        {"env": "GGML_CUDA_NK_DSPARK_HEAD",  "off": "0", "why": "DSpark head kernel (NEONKERN: 100K ABBA -1.36% ms/round, identical)"},
        {"env": "GGML_CUDA_DSPARK_HEAD",     "off": "0", "why": "DSpark head fusion"},
        {"env": "GGML_CUDA_PREFILL_FUSE_GLU_ACTQ",  "off": "0", "why": "prefill glue: GLU + activation quant fused (0.7.5)"},
        {"env": "GGML_CUDA_PREFILL_FUSE_NORM_ACTQ", "off": "0", "why": "prefill glue: norm + activation quant fused (0.7.5)"},
        {"env": "GGML_CUDA_FUSE_RELMERGE",   "off": "0", "why": "FUSE4: HOME 3090 Ti 100K ABBA x6 +0.87% decode (all four), byte-identical"},
        {"env": "GGML_CUDA_FUSE_KVCONV",     "off": "0", "why": "FUSE4"},
        {"env": "GGML_CUDA_FUSE_MIXNORMV",   "off": "0", "why": "FUSE4"},
        {"env": "GGML_CUDA_FUSE_QKVNORM",    "off": "0", "why": "FUSE4"}
      ],
      "apply_env": [
        {"env": "LLAMA_NK_DEV_MASK",    "value": "1",    "why": "device-side DSpark / SJ-KVaRN far masks (0.7.5 Inkling default)"},
        {"env": "LLAMA_NK_KV_PAD",      "value": "4096", "why": "coarser deep-context n_kv padding step (0.7.5 Inkling default)"},
        {"env": "GGML_CUDA_Q8TC",       "value": "2",    "why": "tensor-core dense Q8_0 matvec T=4..8, hi/lo activations; REL075 E21 ub5 dKLD -4.4e-5 (mode 1 +1.05e-4 fails: opt-in)"},
        {"env": "GGML_CUDA_Q8TC_M1",    "value": "g",    "why": "Q8TC-PT: grouped launches run mode 1 under mode 2; HOME 3090 Ti 350 W NQ 100K ABBA x6 -1.07% ms/round (6/6 seeds), kld4x paired dKLD -0.04e-4 +/- 0.50e-4; off: GGML_CUDA_Q8TC_M1=0"},
        {"env": "GGML_CUDA_INKGQA_FAR", "value": "1",    "why": "GQA far-attention prefill kernel (SURGE-FA, 0.7.5 default)"},
        {"env": "GGML_CUDA_INKGQA_SWA", "value": "1",    "why": "same kernel family on the SWA layers (with FAR+RELF +34.5% 100K prefill; E21 = FAR+RELF)"},
        {"env": "LLAMA_INKFA_RELF",     "value": "1",    "why": "relative-bias factor form, no [n_head, extent, T] table (0.7.5 default)"}
      ],
      "watch": [
        {"env": "LLAMA_MOE_CACHE_TIGHT_PACK", "why": "mixed expert counts share a bank group + leftover bytes become slots; token-exact only with prior bonus 0 and CPU split 0, KLD + speed gate pending"},
        {"env": "LLAMA_DSPARK_DRAFT_SJKVARN", "why": "measured slower (-3.0% at 100K): keep off"},
        {"env": "LLAMA_HEAD2",                "why": "SURGE-HEAD: not a speedup on Inkling: keep off"},
        {"env": "LLAMA_ELASTIC_KV",           "why": "SURGE-cache: elastic KV, default on in the 8ink/10ink/12ink presets (ELASTICON, kill switch LLAMA_ELASTIC_KV=0; 2+ cards also need LLAMA_ELASTIC_KV_MGPU=1); 24ink/24ink-mu4 off (whole model on the card, no expert cache loan)"},
        {"env": "LLAMA_MOE_KVTAIL",           "why": "ING-S1: expert slots give pages back to the KV tail (needs LLAMA_ELASTIC_KV=1), gate pending"},
        {"env": "LLAMA_MOE_KVTAIL_D2D",       "why": "ING-S1: tail give-back moves hot experts on the device, gate pending"},
        {"env": "GGML_CUDA_GRAPH_SUPERSEDE",  "why": "8GB-RESTORE: erase older same-row-shape CUDA graphs (1, 2 = per split), gate pending"},
        {"env": "LLAMA_PRESET_UB_CEILING",    "why": "PRESET-CEILINGS: raise the small presets' -ub ceiling, gate pending"},
        {"env": "LLAMA_FIT_COUNT_SCRATCH",    "why": "FIT-SCRATCH: count the writing scratch in the fit (may lower ctx), gate pending"}
      ],
      "best": {
        "24g":   {"preset": "24ink", "args": "", "env": "", "file": "NQ",
                  "evidence": "REL074/INKCOMP 11-24: 24ink -b 2048 -ub 1024 + DSpark, NQ 100K 3090; INKUB 12-03: one slot = auto ub ceiling 2048 (ladder)"},
        "small": {"preset": "12ink", "args": "", "env": "", "file": "S34d",
                  "evidence": "INKSMALL2/INKSTREAM 11-24 (8/10/12ink by card)"}
      }
    },
)ARCHJSON",
R"ARCHJSON(
    {
      "name": "Qwen3.8 27B (24dense)",
      "structure": {"keys": ["ssm.state_size"], "no_keys": ["expert_count", "hyper_connection.count", "attention.indexer.top_k", "ple.layers"], "tensors": ["ssm_beta|ssm_ba"]},
      "arch": ["qwen35"],
      "shape": {"n_layer": 64, "n_embd": 5120},
      "ub": {"ladder": true, "ceiling_24g": 2048, "needs_ctx": false, "batch_24g": 0,
             "why": "UBDEFAULT: 4096 vs 2048 no prefill gain, 16-token replies -26%/-29% -> 2048"},
      "lean_prompt": {"24g": "auto", "small": "auto", "why": "dense: the MoE-only rule never fires"},
      "kv": {"type_k": "sjkvarn4", "type_v": "sjkvarn4", "why": "24dense preset"},
      "spec": {"type": "draft-dflash", "model": "Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf", "model_alt": [],
               "preset": "24dense", "kill_env": "LLAMA_DSPINE_DEFAULT", "opt_in": true, "min_gpu_mib": 23552,
               "type_k": "tq5_0", "type_v": "turbo4", "sampling": "probabilistic",
               "n_max": 7, "n_min": 0, "p_min": 0.0, "mb_mtp": true, "fit": "off",
               "env_kill": "LLAMA_DSPINE_STACK",
               "env": [
                 {"env": "GGML_CUDA_FATTN_D128_TQ5T4", "value": "1",      "why": "D128 tq5_0/turbo4 draft attention kernel"},
                 {"env": "LLAMA_DSPINE_FAST",          "value": "1",      "why": "DSpine fast draft graph"},
                 {"env": "GGML_CUDA_DSPINE_FUSE",      "value": "2",      "why": "fused DSpine ops, exact form"},
                 {"env": "GGML_CUDA_MMQ_FEW",          "value": "draftx", "why": "few-row quantized matmul on the draft graph, exact"},
                 {"env": "GGML_CUDA_MMQ_EXACT",        "value": "1",      "why": "exact few-row LM head"}
               ],
               "env_why": "DSpine decode stack, set only when this row's drafter runs: +3.19% tok/s vs plain DSpine, 6/6 seeds, same tokens and rounds (3090 Ti 350 W, P76, chat temp 1, 98.8K fill, 5,120 tok, ABBA); each value =0 turns that one off, LLAMA_DSPINE_STACK=0 turns all five off",
               "why": "DSpine b16 beside the model, one slot, OPT-IN (LLAMA_DSPINE_DEFAULT=1); the MTP head stays the default: on fresh private text at 100K DSpine is -2.3% vs MTP (95% CI -5.9% .. +1.2%, 0/6 seeds faster; 3090 Ti 350 W, P76, chat temp 1, 5,120 tok), short of the 'considerably faster' bar (DSPEVID 11-27)"},
      "spec_note": "built-in MTP head: spec-defaults.cpp row qwen35 (draft-mtp-adaptive); draft KV left to the resolver on purpose (DSJ + RM24H need unset -ctkd/-ctvd; 11-19 loss came from overriding them); a prompt with images runs that request without the drafter (M-RoPE gap, 0.7.5 server fix)",
      "parallel": 1,
      "env_on": [
        {"env": "LLAMA_KV_TIER_FAST_PATH", "off": "0", "why": "cache VMM probe and throttle steady-state KV-tier check (default ON in code; =0 kill switch)"}
      ],
      "apply_env": [
        {"env": "GGML_CUDA_AIT_V8",           "value": "1",    "why": "warp-pair cp.async SMEM ring kernel for AIT3/AIT4 at NT=7..8, bit-exact (=0 kill switch)"},
        {"env": "GGML_CUDA_Q4P_EW",           "value": "1",    "why": "fused elementwise decode ops (=0 kill switch)"},
        {"env": "GGML_CUDA_Q8P",              "value": "0",    "why": "off: the standard Q8_0 kernels take 3.9% less time a round on UD-Q5_K_XL at 100K (3090 Ti 350 W, one user, drafter on), level on P76, -1.5% with four users without a drafter; KLD unchanged (=1 planar Q8_0)"},
        {"env": "GGML_CUDA_SMALLGEMV",        "value": "1",    "why": "small-dimension decode GEMV (=0 kill switch)"},
        {"env": "GGML_CUDA_VGEMV_EXP",        "value": "1",    "why": "expanded vector GEMV (=0 kill switch)"},
        {"env": "GGML_CUDA_Q4P_GDNR",         "value": "1",    "why": "fused GDN recurrence + row norm, 0-ULP (=0 kill switch; 27B 24dense 100K 6/6 faster +0.20%, replies identical 6/6, CYCLE1B 12-17)"},
        {"env": "GGML_CUDA_Q4P_GDNR_COLS",    "value": "2",    "why": "2-column GDN state tiling, ships with Q4P_GDNR (=1 kill switch)"},
        {"env": "GGML_CUDA_GDN_REC_SIDE",     "value": "1",    "why": "GDN ingredient record on the side stream, ships with Q4P_GDNR (=0 kill switch)"},
        {"env": "GGML_CUDA_Q4_FA_FIXUP_FAST", "value": "1",    "why": "empty-split-skipping Stream-K fixup for 256-wide heads (=0 kill switch)"},
        {"env": "LLAMA_SAMPLER_RESERVE_KEEP", "value": "1",    "why": "skip scheduler reserve when sampler chain composition is unchanged, bit-exact (=0 kill switch)"},
        {"env": "LLAMA_P35_SAMPSIG",          "value": "1",    "why": "avoid reserve when server drops GPU top-K sampler at think close, bit-exact (=0 kill switch)"},
        {"env": "LLAMA_DRAFT_HEAD_Q4",        "value": "1",    "why": "compact Q4_0 MTP draft LM head (=0 kill switch)"},
        {"env": "LLAMA_DRAFT_HOT_AI",         "value": "1",    "why": "live 2K prompt-hot vocab refresh on compact Q4_0 draft head (=0 kill switch)"},
        {"env": "GGML_CUDA_MTP_DRAFT_FAST",   "value": "1",    "why": "fused Q4_0 MTP draft head + Top-K + gather kernel (=0 kill switch)"},
        {"env": "LLAMA_NK_KV_PAD",            "value": "4096", "multi_slot_value": "1024", "small_skip": true, "why": "coarser n_kv padding step to eliminate 256-cell CUDA graph recaptures (4096 on 24 GB 1u, 1024 on 24 GB multi-slot; skipped on small cards so Q4P_MU 2048-cell auto pad stays active on 16dense -np 2..4; =0 kill switch)"},
        {"env": "LLAMA_NK_KV_PAD_MIN",        "value": "0",    "small_skip": true, "why": "apply n_kv pad from first decode step on 24 GB cards so short chats avoid repeated graph recaptures (=4096 kill switch)"},
        {"env": "LLAMA_Q4S_WIN",              "value": "1",    "single_slot": true, "single_card": true, "small_skip": true, "why": "zero-copy h_nextn_dev, per-width MTP CUDA graph plan slots, and skipped unused state snapshots (1-card 24 GB -np 1 only; =0 kill switch)"},
        {"env": "LLAMA_TOPK_PLAIN",           "value": "0",    "single_slot": true, "single_card": true, "small_skip": true, "why": "keep plain no-draft decode fast under LLAMA_Q4S_WIN=1 (1-card 24 GB -np 1 only)"},
        {"env": "LLAMA_Q4S_DQ",               "value": "1",    "single_slot": true, "single_card": true, "small_skip": true, "why": "device-side draft probability query under LLAMA_Q4S_WIN=1 (1-card 24 GB -np 1 only; =0 kill switch)"},
        {"env": "LLAMA_MTP_DEVICE_FEEDBACK",  "value": "1",    "single_slot": true, "single_card": true, "small_skip": true, "why": "device-side MTP hidden state feedback (1-card 24 GB -np 1 only; =0 kill switch)"},
        {"env": "LLAMA_MTP_PIPELINE",         "value": "0",    "single_slot": true, "single_card": true, "small_skip": true, "why": "keep sequential device feedback under PIPESTOP (1-card 24 GB -np 1 only)"},
        {"env": "LLAMA_Q4S_PIPESTOP",         "value": "0.25", "single_slot": true, "single_card": true, "small_skip": true, "why": "exact keep-then-decide MTP confidence stop tuned for dense verify/draft cost ratio (1-card 24 GB -np 1 only; =0 kill switch)"},
        {"env": "LLAMA_Q4S_PIPESTOP_SURV",    "value": "0.15", "single_slot": true, "single_card": true, "small_skip": true, "why": "cumulative survival floor for PIPESTOP (1-card 24 GB -np 1 only)"},
        {"env": "LLAMA_Q4S_PIPESTOP_NMIN",    "value": "4",    "single_slot": true, "single_card": true, "small_skip": true, "why": "minimum kept draft tokens before early stop (1-card 24 GB -np 1 only)"},
        {"env": "LLAMA_Q4S_PIPESTOP_NMAX",    "value": "7",    "single_slot": true, "single_card": true, "small_skip": true, "why": "allow PIPESTOP MTP draft depth up to 7 on 1-card 24 GB 1u (-np 1 only; =4 kill switch)"},
        {"env": "GGML_CUDA_Q8P_GDNG_KEEP",    "value": "1",    "single_slot": true, "single_card": true, "small_skip": true, "why": "27B GDN gate matrices stay plain for the gate kernel: decode +1.74% at 100K, replies identical 9/9, KLD 0 at 8 rows (1-card 24 GB -np 1; over 8 rows it rounds differently, KLD 0.00044)"},
        {"env": "GGML_CUDA_FA_I8QK_PV16",     "value": "0",    "why": "FP32 value sums in the int8 prompt path: 27B KLD at 100K 0.00132 -> 0.00088 on its own replies, prompt speed -0.1 to -0.8% (=1: FP16 sums)"}
      ],
      "watch": [
        {"env": "GGML_SJKVARN_TILE_SKIP", "why": "SJ-KVaRN tile skip: off in code; the small-card LSA presets set =1 (common/preset.cpp)"},
        {"env": "GGML_CUDA_GRAPH_SUPERSEDE", "why": "8GB-RESTORE: erase older same-row-shape CUDA graphs (1, 2 = per split), gate pending"},
        {"env": "LLAMA_PRESET_UB_CEILING",   "why": "PRESET-CEILINGS: raise the dense presets' -ub ceiling, gate pending"},
        {"env": "LLAMA_FIT_COUNT_SCRATCH",   "why": "FIT-SCRATCH: count the writing scratch in the fit (8dense may fall under 200K), gate pending"},
        {"env": "LLAMA_FIT_COUNT_GROWTH",    "why": "the fit counts what a full tiered KV cache keeps on the card and its whole record table (smaller context without -c); 2 = with several users the whole cache, gate pending"},
        {"env": "LLAMA_LSA_COMP_DROP",       "why": "BC-LSASMALL fix A (COMP=1 only), KLD gate pending"},
        {"env": "LLAMA_LSA_COMP_VAR",        "why": "BC-LSASMALL fix B (COMP=1 only), KLD gate pending"},
        {"env": "GGML_CUDA_GDNG_FAST",       "why": "multi-row Q8_0 GDN gate kernel for T up to 32 (implies GGML_CUDA_Q8P_GDNG_KEEP): on in code, =0 is the legacy gate kernel"},
        {"env": "GGML_CUDA_AIT_FUSE_ACT",    "why": "fused SwiGLU, Add+RMSNorm+Mul, and GDN gated-norm with AIT/AIT5 activation prep (off by default in v0.9.1 for 10/12 GB 27B byte-exactness; opt-in =1, bit-exact =2 in v0.9.2)"}
      ],
      "best": {
        "24g":   {"preset": "24dense", "args": "", "env": "", "file": "P76",
                  "evidence": "REL07x speed gates, P76 24dense one slot (ub 2048, DSJ + RM24H; MTP adaptive 3..7; DSpine b16 n-max 7 only with LLAMA_DSPINE_DEFAULT=1 and its file beside the model)"},
        "small": {"preset": "12dense", "args": "", "env": "", "file": "P76",
                  "evidence": "V07 small-card presets (LSA + MTP)"}
      }
    },
)ARCHJSON",
R"ARCHJSON(
    {
      "name": "Mistral 5 NemoChonk (Nano, Flash)",
      "structure": {"keys": ["ssm.state_size", "hyper_connection.count", "moe_latent_size", "attention.indexer.top_k"], "no_keys": ["ple.layers", "attention.compress_ratios"], "tensors": ["ssm_beta|ssm_ba", "hc_attn_mix"]},
      "arch": ["nemochonk"],
      "veto": ["GGML_CUDA_Q8P"],
      "ub": {"ladder": true, "ceiling_24g": 4096, "needs_ctx": false, "batch_24g": 0,
             "why": "with --no-op-offload (moe_boot_rows_cap) or default-ON LLAMA_NANO_B1_PREFILL (nano_b1_cap), permanent MoE cache reserve stays capped at 512 rows while dynamic ub runs up to 4096; disabling B1 (=0 or LLAMA_DEFAULTS=legacy) with op-offload keeps the 1024 cap so decode expert cache is preserved"},
      "lean_prompt": {"24g": "auto", "small": "auto",
             "why": "auto = the engine's free-MiB rule"},
      "kv": {"type_k": "sjkvarn4", "type_v": "sjkvarn4", "why": "Jake 12-17: KV is SJ-KVaRN 4/4 on every NemoChonk target (LLAMA_INK_KV44 engine default; indexer keys Q8_0 in code)"},
      "spec": null,
      "spec_note": "built-in MTP head on by default for >= 16 GB GPUs: spec-defaults.cpp row nemochonk (draft-mtp-adaptive); auto-disabled on <= 12 GB GPUs to preserve MoE expert cache VRAM",
      "parallel": 1,
      "env_on": [
        {"env": "LLAMA_INK_KV44",                 "off": "0", "legacy_off": true, "why": "SJ-KVaRN 4/4 KV cache default for NemoChonk (=0 or LLAMA_DEFAULTS=legacy = F16)"},
        {"env": "LLAMA_M5_SMQA",                  "off": "0", "legacy_off": true, "why": "sparse MQA gather for SJ-KVaRN 4/4 decode/draft <=8 tok/stream (single & multi-stream; =0 or LLAMA_DEFAULTS=legacy off; =2 opt-in prefill)"},
        {"env": "GGML_CUDA_MOE_REDUCE_PAR",       "off": "0", "legacy_off": true, "why": "sm_80+ bit-exact parallel MoE expert combine (-34.5% two-bank combine; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "GGML_CUDA_TOPK_REDUX",           "off": "0", "legacy_off": true, "why": "sm_80+ bit-exact warp-reduction router top-k (-3.2..-8.2%; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_HOST_LITE1",               "off": "0", "legacy_off": true, "why": "single-thread submit for tiny lite CPU graph parts (+0.5 tok/s Nano / +2.7% Qwen4 / +7.3% Inkling, bit-exact; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_GRAMMAR_SHARED_RULES",     "off": "0", "legacy_off": true, "why": "share immutable grammar rules across clones (29.7 -> 2.6 us, exact; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_NANO_MMID2",               "off": "0", "legacy_off": true, "why": "sm_86 UP-only MXFP4/AIF25_V3 routed-expert decode kernel (LARGE=false, AIF25_MAX_N=5, +2.14..+2.21% bit-exact; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_MOE_OG_EARLY_DEMAND",      "off": "0", "legacy_off": true, "why": "1-GPU ONEGRAPH exact early demand overlap behind attention (+4.31 warm / +5.44 cold tok/s bit-exact; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_NANO_MTP_NARROW",          "off": "0", "legacy_off": true, "why": "1-slot MTP catch-up stores K/V + indexer keys only (F16 + SJ-KVaRN 4/4, +0.56 tok/s decode +2.0% prefill bit-exact; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_SPEC_VGRAPH",              "off": "0", "legacy_off": true, "why": "1-slot per-width verify graph plan reuse (+0.9% decode, >=16 GiB GPU; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "GGML_CUDA_ROUTER_EPILOGUE_FUSE", "off": "0", "legacy_off": true, "why": "single-launch fused sigmoid-MoE router epilogue (+2.0..+3.2% decode, 0.000000 KLD drift; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_NANO_MMID_DOWN",           "off": "0", "legacy_off": true, "why": "sm_86 large-K MXFP4 routed-expert down-proj decode kernel (+1.5..+1.6% decode, bit-exact n=1..7; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_NANO_B1_MU",               "off": "0", "legacy_off": true, "why": "layer-major prefill with -np > 1: one reading slot at a time, passes of <= 16384 tokens while others generate; =0 or LLAMA_DEFAULTS=legacy off"},
        {"env": "LLAMA_NANO_B1_PREFILL",          "off": "0", "legacy_off": true, "why": "Nano layer-major prefill (+190% 98K prefill, preserves decode MoE cache at ub 4096; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_B1_CKPT_IN_PASS",          "off": "0", "legacy_off": true, "why": "capture near-end prompt checkpoint (n_tokens - n_ubatch - 4) inside single B1 prefill pass (=0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_NANO_IDX_PREFILL",         "off": "0", "legacy_off": true, "why": "DSA prefill-only (n_tok_s > 16) causal mrange + sub-tiled packed mask + radix top-2048 (0.00e+00 NMSE; =0 or LLAMA_DEFAULTS=legacy off)"}
      ],
      "apply_env": [
        {"env": "GGML_CUDA_TOPK_TIE_KEY",     "value": "1",     "why": "tie-stable large-k selector: the top-2048 token selection of the sparse-attention layers must not flip on ties between runs (=0 kill switch)"},
        {"env": "GGML_CUDA_TOPK_SELECT",      "value": "1",     "why": "zero-scratch radix select for k=2048 sparse-attention top-k: avoids ~450+ MiB CUB sort fallback OOM on 100K prefill and speeds up deep decode (=0 kill switch)"},
        {"env": "LLAMA_MOE_CACHE_PRIOR_BONUS","value": "0.04",  "cap_default": true, "why": "4% flat decode-only VRAM cache-prior bias on offloaded Mistral 5 Nano (prompt stays 100% unbiased; --moe-cache-prior 0.10 fast opt-in, --moe-cache-prior 0 exact unbiased, or LLAMA_DEFAULTS=legacy off)"},
        {"env": "GGML_MOE_CPU_SPLIT",         "value": "1",     "cap_default": true, "single_slot": true, "single_card": true, "no_tsplit": true, "why": "native ONEGRAPH CPU-split for single-slot single-card Mistral 5 Nano (np=1 only; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE", "value": "0", "cap_default": true, "why": "keep hybrid 4-gram relay in-place (<= rs_cap) on NemoChonk so wide w15/w23/w31 rounds do not trigger 286-544 ms offloaded-MoE miss storms + non-SMQA fallback + GDP checkpoint/replay stalls (=1 or LLAMA_DEFAULTS=legacy restores wide AIMD)"},
        {"env": "LLAMA_M5_GDP_TAPEFOLD",      "value": "1",     "cap_default": true, "single_slot": true, "no_tsplit": true, "sm80_only": true, "why": "1-plane 128x64 fused GDP linear attention (+4.0% decode, -57 MiB/seq RS; sm_80+ layer-split 1-slot only; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_NANO_DRAFT_SHORTLIST", "value": "65536", "cap_default": true, "why": "zero-copy 65K Tekken frequency-ranked prefix draft head (target verify stays full vocab so p/q is exact; +7.3% decode; =0, LLAMA_NANO_SHORTLIST_FORCE=0, or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_NANO_FUSE_DRAFT0",     "value": "1",     "cap_default": true, "why": "fuse accepted-token MTP catch-up + draft-0 into one launch and skip MoE FFN on catch-up rows (=0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "GGML_CUDA_COMPACT_NUCLEUS",  "value": "1",     "cap_default": true, "why": "fused GPU compact nucleus sampler (top_k<=64, top_p, min_p, temp, dist) with zero host logit D2H (=0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_MTP_DRAFT_AHEAD",      "value": "1",     "cap_default": true, "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "max_ctx": 163840, "paired_group": "mtp_draft_ahead", "why": "overlapped GPU draft-ahead paired with EXACT_PQ=1 and GPU_VERIFY=1 (24 GB 1-card 1-slot <=160K ctx only; =0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_MTP_AHEAD_EXACT_PQ",   "value": "1",     "cap_default": true, "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "max_ctx": 163840, "paired_group": "mtp_draft_ahead", "why": "exact p/q acceptance paired with LLAMA_MTP_DRAFT_AHEAD=1 (=0 disables paired trio)"},
        {"env": "LLAMA_MTP_GPU_VERIFY",       "value": "1",     "cap_default": true, "single_slot": true, "single_card": true, "small_skip": true, "no_tsplit": true, "max_ctx": 163840, "paired_group": "mtp_draft_ahead", "why": "GPU-side verify IDs paired with LLAMA_MTP_DRAFT_AHEAD=1 (auto-guarded >160K ctx / <24 GB; =0 disables paired trio)"},
        {"env": "GGML_CUDA_TOPK_HIST_DIRECT", "value": "1",     "cap_default": true, "sm80_only": true, "why": "sm_80+ multi-CTA 12-bit histogram Top-K + direct sparse FA indices (=0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "GGML_CUDA_NANO_HC_FUSE",     "value": "1",     "cap_default": true, "sm80_only": true, "why": "sm_80+ fused 3-stream hyper-connection projection + RMSNorm (=0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "LLAMA_NANO_GPU_MASK",        "value": "1",     "cap_default": true, "sm80_only": true, "why": "sm_80+ GPU-side causal/SWA F16/F32 mask generation (=0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "GGML_CUDA_AMP_EVICT_FIRST",  "value": "1",     "cap_default": true, "sm86_only": true, "why": "sm_86 L2::evict_first + .L2::256B weight streaming hints on T<=8 (=0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "GGML_CUDA_AMP_L2_SWIZZLE",   "value": "1",     "cap_default": true, "sm86_only": true, "why": "sm_86 bijective 2D L2-aware CTA rasterization (=0 or LLAMA_DEFAULTS=legacy off)"},
        {"env": "GGML_CUDA_AMP_QPTX",         "value": "1",     "cap_default": true, "sm86_only": true, "why": "sm_86 bit-exact activation-quantizer PTX (=0 or LLAMA_DEFAULTS=legacy off)"}
      ],
      "watch": [
        {"env": "LLAMA_MOE_CACHE_TIGHT_PACK", "why": "mixed expert counts share a bank group + leftover bytes become slots; token-exact only with prior bonus 0 and CPU split 0, KLD + speed gate pending"},
        {"env": "LLAMA_MOE_VERIFY_D2D_PROMOTE", "why": "accepted verify misses copied on the card; acts only with LLAMA_NANO_EXACT_PF=1 + LLAMA_NANO_EXACT_PF_VERIFY=1 and draft-ahead, gate pending"},
        {"env": "GGML_CUDA_ROUTERT_V2",      "why": "solo slowdown on Nano: keep OFF"},
        {"env": "LLAMA_MOE_IDLE_PREFETCH",   "why": "-10.3 tok/s regression on Nano: keep OFF"},
        {"env": "LLAMA_SPEC_XBYTE",          "why": "-3.5 tok/s regression on Nano: keep OFF"},
        {"env": "LLAMA_NANO_HYBRID_TREE",    "why": "-1.5..-2.5% regression on offloaded MoE: keep OFF"},
        {"env": "LLAMA_MOE_OG_SKIP",         "why": "lossy and slower on Nano: keep opt-in only"},
        {"env": "GGML_CUDA_UNION_SFA",       "why": "plain F16 KV only (rejects SJ-KVaRN 4/4): keep OFF"}
      ],
      "best": {
        "24g": null,
        "small": null
      },
      "best_note": "r4.7 Nano proven defaults wired via capability predicates (LLAMA_DEFAULTS=legacy reverts all new quick-win defaults)"
    },
)ARCHJSON",
R"ARCHJSON(
    {
      "name": "Qwen3.8 Flash-Next",
      "structure": {"keys": ["ssm.state_size", "expert_count"], "no_keys": ["hyper_connection.count", "attention.indexer.top_k", "ple.layers", "moe_latent_size"], "tensors": ["ssm_beta|ssm_ba"]},
      "arch": ["qwen35moe"],
      "ub": {"ladder": true, "ceiling_24g": 4096, "needs_ctx": false, "batch_24g": 0,
             "why": "UBDEFAULT generic 24 GB ceiling (no Flash-Next sweep yet)"},
      "lean_prompt": {"24g": "auto", "small": "auto",
             "why": "the free-MiB rule is the Flash-Next 12 GB pick (24 GB: prompt 0.980x, writing 0.984x)"},
      "kv": {"type_k": "sjkvarn4", "type_v": "sjkvarn4", "why": "AI4 ship config"},
      "spec": null,
      "spec_note": "MTP head ships as a -md file: no automatic drafter yet (needs a file-name rule)",
      "parallel": 0,
      "env_on": [
        {"env": "LLAMA_SMALL_CARD_AUTO", "off": "0", "why": "small-card prompt plan (host carry + async staging)"},
        {"env": "LLAMA_UB_SMALL_CARD_CAP", "off": "0", "why": "-ub 6144 cap below 14,336 MiB free"}
      ],
      "apply_env": [],
      "watch": [
        {"env": "LLAMA_MOE_CACHE_TIGHT_PACK", "why": "mixed expert counts share a bank group + leftover bytes become slots; token-exact only with prior bonus 0 and CPU split 0, KLD + speed gate pending"}
      ],
      "best": {
        "24g": null,
        "small": null
      },
      "best_note": "not frozen yet: take the 0.7 AI4 release gate config before the next Flash-Next release"
    },
    {
      "name": "Qwen4-35B-A3B (qwen4exp files)",
      "structure": {"keys": ["ssm.state_size", "expert_count", "hyper_connection.count", "attention.indexer.top_k", "attention.compress_ratios"], "no_keys": ["moe_latent_size"], "tensors": ["ssm_beta|ssm_ba", "hc_attn_down"]},
      "arch": ["qwen4exp"],
      "shape": {"n_layer": 40, "n_embd": 2048},
      "ub": {"ladder": true, "ceiling_24g": 4096, "needs_ctx": false, "batch_24g": 0,
             "why": "UBDEFAULT generic 24 GB ceiling"},
      "lean_prompt": {"24g": "auto", "small": "auto", "why": "auto = the engine's free-MiB rule"},
      "kv": {"type_k": "sjkvarn4", "type_v": "sjkvarn4", "why": "SJ-KVaRN 4/4 ship config"},
      "spec": null,
      "spec_note": "DFlash 2 companion beside model at -np 1 when present & VRAM fits (draft-dflash, auto:q4df49k, copy-json, copy-first 7), else built-in MTP head (spec-defaults.cpp row qwen4exp: draft-mtp-adaptive, n-max 7 on 24 GB 1u / 3 on -np > 1 or small cards, vocab map auto 65K)",
      "parallel": 1,
      "env_on": [
        {"env": "GGML_CUDA_Q4P_GDNG",                 "off": "0",    "why": "fused GDN gate projection (default ON in code)"},
        {"env": "GGML_CUDA_Q4P_QKNR",                 "off": "0",    "why": "fused QK norm + RoPE (default ON in code)"},
        {"env": "GGML_CUDA_AI65NL_SK_MAX",            "off": "4",    "why": "AI65NL bm64 split-K capped at 2 = deterministic atomic sum, same-seed runs repeat (default in code)"},
        {"env": "LLAMA_SPEC_COPY_FIRST_INDEX",        "off": "0",    "why": "flat 2-token bigram index for copy-first src=all (default ON in code)"},
        {"env": "LLAMA_Q4S_WIN_TOPK_REARM",           "off": "0",    "why": "re-arm GPU top-K after think-block close under LLAMA_Q4S_WIN=1 (default ON in code)"},
        {"env": "LLAMA_PLE_HINT",                     "off": "0",    "why": "early async PLE page prefetch when falling back to on-demand disk reads (no-op when RAM-resident)"},
        {"env": "GGML_CUDA_Q4_QSA_TOPK_HIST",         "off": "0",    "why": "auto multi-CTA 11-bit histogram QSA top-K above 24,576 pools (>196K ctx; =1 forces always, =0 off)"},
        {"env": "GGML_CUDA_Q4_LID_FAST",              "off": "0",    "why": "auto streaming F16 lightning-indexer rows kernel above 8,192 pools (>64K ctx; 0-ULP, =1 forces always, =0 off)"},
        {"env": "GGML_CUDA_Q4_SJKVARN_COMPACT_DIRECT_SEL", "off": "0", "why": "auto direct-sel O(K*T) compact union above 224K ctx (=1 forces always, =0 off)"},
        {"env": "LLAMA_MOE_ONEGRAPH",                 "off": "0",    "why": "GPU-side decode MoE cache lookups on host offload (default ON; no-op when experts resident)"},
        {"env": "GGML_MOE_PREFETCH_ASYNC",            "off": "0",    "why": "asynchronous device-side MoE expert prefetch (default ON; =0 synchronous fallback)"},
        {"env": "LLAMA_MOE_PREFETCH_AFTER_FFN",       "off": "0",    "why": "schedule next-layer MoE prefetch after post-attention FFN input (default ON)"},
        {"env": "GGML_MOE_PF_YIELD",                  "off": "0",    "why": "yield prefetch copy stream cleanly between layer dispatches (default ON)"},
        {"env": "LLAMA_INK_STREAM_DIRECT",            "off": "0",    "why": "direct H2D streamed expert copies from page-locked host memory on small cards (default ON for qwen4exp)"},
        {"env": "LLAMA_MTP_KEEP_GPU",                 "off": "0",    "why": "keep MTP nextn layer on GPU under --cpu-moe / small-card fit (default ON)"}
      ],
      "env_exceptions": [
        {"env": "LLAMA_UB_SMALL_CARD_CAP", "value": "0", "setter": "spec-defaults.cpp", "by": "MTPSHORT",
         "when": "1 slot, slot context <= LLAMA_QWEN4_MTP_CTX_MAX (163840), 24 GB class, DFlash 2 companion beside the model, variable unset",
         "why": "the gated MTPSHORT config is built-in MTP + ub 4096 (G15a/G17/G19/G21 vs v0.8.2.2/v0.8.2.3, strict mb confirmed by G23d-f); with ~5 GB free after weights the free-MiB cap cuts the ub ladder ceiling to 2048; logged at boot; LLAMA_QWEN4_MTP_CTX_MAX=0 turns MTPSHORT off"},
        {"env": "LLAMA_UB_SMALL_CARD_CAP", "value": "0", "setter": "spec-defaults.cpp", "by": "MTPUB",
         "when": "auto-picked 1-slot built-in MTP (any qwen4exp file with an MTP head, gated on Qwen4-35B-A3B 24gb_hq only), no DFlash 2 companion beside the model, -c given and <= LLAMA_QWEN4_MTP_CTX_MAX (163840), one 24 GB-class GPU, variable unset",
         "why": "same ub 4096 ceiling as MTPSHORT so prompt speed does not depend on the companion file (G23 model_only dir ub 2048 vs MTPSHORT 4096: prefill ~+9%); gate G23d/G23f/G23e; logged at boot; LLAMA_QWEN4_MTP_CTX_MAX=0 turns it off"},
        {"env": "LLAMA_UB_SMALL_CARD_CAP", "value": "0", "setter": "spec-defaults.cpp", "by": "DF2UBCTX",
         "when": "opt-in only: LLAMA_QWEN4_DF2_UB_CTX_MAX set and slot context <= it, variable unset",
         "why": "flag-off DF2UBCTX keeps ub 4096 with DFlash 2 at short slot contexts; logged at boot"}
      ],
)ARCHJSON",
R"ARCHJSON(
      "apply_env": [
        {"env": "GGML_CUDA_Q4P_MU_LID_FAST", "value": "1", "why": "MTPLIM L1 multi-user lightning indexer, rounding-level differences only (mode=2 check 0 mismatches at 1e-4 rel); flag-only gate Taichi 3090 300 W: 4u100K +14.35%, 4u32K +9.24%, 1u +0.32%; L12 (with HC_PREFILL_MIN_T=128) 2u..8u +3.5..+13.0% (=0 kill switch)"},
        {"env": "GGML_CUDA_Q4P_HC",                   "value": "1",    "why": "fused HC projection kernels (HC_EXACT=1: exact for Q6_K up at 2..8 rows; Q8_0: 15-bit activations, not bit-identical, GGML_CUDA_Q4_HC_WIDE=0 = 9..32 rows unfused)"},
        {"env": "GGML_CUDA_Q4P_HC_EXACT",             "value": "1",    "why": "bit-exact HC accumulation for Q6_K up weights at 2..8 rows"},
        {"env": "GGML_CUDA_P35_HC_DOWN",              "value": "3",    "why": "decode hc down: 4-warp staging + 128-thread finish, 2 rows per warp, bit-identical (=0 kill switch, =1 4 rows per warp; PROF35 G01 +3.2% with AI65PF+RBAN, G02 mode 3 +1.0% more, drafter-on flat)"},
        {"env": "GGML_CUDA_P35_AI65PF",               "value": "1",    "why": "T=1 dense dp4a matvec weight prefetch before LUT/WHT, bit-identical (=0 kill switch)"},
        {"env": "LLAMA_P35_RBAN",                     "value": "1",    "why": "direct-index think-start ban after the answer reserve, same tokens banned (=0 kill switch)"},
        {"env": "LLAMA_SAMPLER_RESERVE_KEEP",         "value": "1",    "why": "skip the scheduler reserve when a new sampler chain has the reserved composition, same output (=0 kill switch; PROF35 G05 3090 Ti 350 W 6-seed paired 100K +0.14% / 32K +0.26%, text identical)"},
        {"env": "LLAMA_P35_SAMPSIG",                  "value": "1",    "why": "no reserve when the server drops the GPU top-K sampler at the think close, same output (=0 kill switch; needs RESERVE_KEEP)"},
        {"env": "GGML_CUDA_Q4P_EW",                   "value": "1",    "why": "fused elementwise decode ops"},
        {"env": "GGML_CUDA_Q4F_GDN_NORM",             "value": "1",    "why": "fused NC=4 GDN gated-RMSNorm epilogue + streaming state I/O"},
        {"env": "GGML_CUDA_Q4F_MTP_HC",               "value": "1",    "why": "fused Q5_K MTP draft HC projection"},
        {"env": "GGML_CUDA_Q4F_Q8P_GLU",              "value": "1",    "why": "fused gate+up+SwiGLU planar Q8_0 decode at T=2..8 (0-ULP)"},
        {"env": "GGML_CUDA_Q4F_Q8P_MMGV24",           "value": "1",    "why": "grouped planar Q8_0 Q+K+V at T=2..4 (0-ULP)"},
        {"env": "GGML_CUDA_Q4F_Q8P_NOSPILL",          "value": "1",    "why": "spill-free k_q8p_mmv launch bounds (0-ULP)"},
        {"env": "GGML_CUDA_Q4F_DGROUP_M4",            "value": "1",    "why": "no-split-K direct-grouped K=512 MoE down kernel with strided ids (0-ULP)"},
        {"env": "GGML_CUDA_Q4F_MOEGLU_FAST",          "value": "1",    "why": "high-occupancy K=2048 routed MoE gate+up+SwiGLU kernel with strided ids (0-ULP)"},
        {"env": "GGML_CUDA_Q4F_AI5_K2048",            "value": "1",    "why": "compile-time K=2048 AIT5_U verify kernel (0-ULP)"},
        {"env": "GGML_CUDA_Q4_AI4_FAST",              "value": "1",    "why": "native sm_86 AmpInt+ 512-K decode + direct-grouped MoE down (0-ULP)"},
        {"env": "GGML_CUDA_Q4_HC_AIPREP",             "value": "1",    "why": "fused HC-up + H256 rotated int8 activation prep for AmpInt+ consumers"},
        {"env": "GGML_CUDA_Q4_AI4_MOE_GLU",           "value": "1",    "why": "fused AmpInt+ routed-expert gate+up+SwiGLU decode"},
        {"env": "GGML_CUDA_Q4_AI65_GLU",              "value": "1",    "why": "fused IMMA AI6.5NL gate+up+GLU verify at T=2..8 (0-ULP)"},
        {"env": "GGML_CUDA_Q4_GDNG_BF16",             "value": "1",    "why": "fused BF16 GDN alpha/beta gate GEMV + bias/softplus/sigmoid across 30 GDN layers (0-ULP)"},
        {"env": "GGML_CUDA_Q4P_GDNR_COLS",            "value": "2",    "why": "NC=2 GDN recurrent state column tiling (0-ULP, 0 MiB VRAM)"},
        {"env": "LLAMA_PLE_RESIDENT",                 "value": "0",    "why": "stream PLE n-gram table on demand from NVMe with auto LLAMA_PLE_HINT=1 (instant boot, zero 20 GiB RAM pin; =1 opts into RAM)"},
        {"env": "LLAMA_PINHOST",                      "value": "auto", "why": "pin host experts in place when host RAM headroom allows (streamed small-card prefill and MoE cache)"},
        {"env": "LLAMA_DRAFT_HEAD_Q4",                "value": "1",    "why": "Q4_0 MTP draft LM head"},
        {"env": "LLAMA_DRAFT_HOT_AI",                 "value": "1",    "why": "live 2K prompt-hot vocab refresh on self-contained AI+ compact Q4_0 draft heads (-38 MiB VRAM)"},
        {"env": "GGML_CUDA_Q8P",                      "value": "1",    "why": "fast Q8_0 decode matvec"},
        {"env": "GGML_CUDA_SMALLGEMV",                "value": "1",    "why": "small-dimension decode GEMV"},
        {"env": "GGML_CUDA_ROUTERGATE",               "value": "1",    "why": "fused MoE router gate"},
        {"env": "GGML_CUDA_VGEMV_EXP",                "value": "1",    "why": "expanded vector GEMV"},
        {"env": "GGML_CUDA_Q4P_MU",                   "value": "1",    "why": "Q4P multi-use decode path"},
        {"env": "GGML_CUDA_Q4_QSA_TOPK_SPLIT",        "value": "1",    "why": "two-stage split top-K QSA indexer"},
        {"env": "GGML_CUDA_Q4_SJKVARN_COMPACT",             "value": "1",    "why": "compact 4-bit sparse SJ-KVaRN FA for gqa=8"},
        {"env": "GGML_CUDA_Q4_SJKVARN_COMPACT_PACKED",      "value": "1",    "why": "direct 1-bit packed mask scan in compact SJ-KVaRN FA"},
        {"env": "GGML_CUDA_Q4_SJKVARN_COMPACT_FAST_GATHER", "value": "1",    "why": "vectorized fragment K/V gather + live_count[1] early-out in compact SJ-KVaRN FA"},
        {"env": "GGML_CUDA_Q4_ATTN_OUT_PREP",              "value": "1",    "why": "Wave 7.1: fused 1-warp TURBO_WHT + attn gate mul + S128 prep after attention (=0 kill switch; =2 verify mode)"},
        {"env": "GGML_CUDA_Q4_FA_FIXUP_FAST",              "value": "1",    "why": "Wave 7.1: shared-metadata empty-split-skipping Stream-K fixup for D=256 (=0 kill switch)"},
        {"env": "GGML_CUDA_Q4_SJKVARN_GATHER_COAL",        "value": "1",    "why": "Wave 7.2: coalesced SJ-KVaRN compact gather stores (=0 kill switch)"},
        {"env": "LLAMA_Q4S_WIN",                      "value": "1",    "single_slot": true, "why": "single-split MTP draft/verify window + SELFCOMMIT (-np 1 only)"},
        {"env": "LLAMA_TOPK_PLAIN",                   "value": "0",    "why": "keep plain no-draft decode fast under LLAMA_Q4S_WIN=1"},
        {"env": "LLAMA_NK_KV_PAD",                    "value": "4096", "single_slot": true, "why": "coarser deep-context n_kv padding step (-np 1 only; preserves Q4P_MU guard on multi-slot)"},
        {"env": "LLAMA_NK_KV_PAD_MIN",                "value": "0",    "single_slot": true, "why": "SHORTCTX35: use the coarse n_kv pad from the first decode step, not only above 4,096 cells, so short chats do not rebuild every per-width graph at each 256-cell crossing (=4096 restores the old floor)"},
        {"env": "GGML_CUDA_MTP_DRAFT_FAST",           "value": "1",    "why": "fused MTP draft head + sampling kernel"},
        {"env": "LLAMA_MTP_DEVICE_FEEDBACK",          "value": "1",    "single_slot": true, "why": "device-side MTP hidden state feedback (-np 1 only)"},
        {"env": "LLAMA_MTP_PIPELINE",                 "value": "0",    "single_slot": true, "why": "keep sequential device feedback under PIPESTOP; LLAMA_MTP_PIPELINE=1 opt-in"},
        {"env": "LLAMA_Q4S_DQ",                       "value": "1",    "why": "device-side draft probability query"},
        {"env": "LLAMA_Q4S_PIPESTOP",                 "value": "0.88", "why": "exact keep-then-decide MTP confidence stop"},
        {"env": "LLAMA_Q4S_PIPESTOP_SURV",            "value": "0.70", "why": "cumulative survival floor for PIPESTOP"},
        {"env": "LLAMA_Q4S_PIPESTOP_NMIN",            "value": "1",    "two_slot_value": "2", "why": "minimum kept draft tokens before early stop (2 on 24 GB 2u to avoid w1 stalls now that N=9..16 verify cliff is closed; =1 kill switch)"},
        {"env": "LLAMA_Q4S_PIPESTOP_NMAX",            "value": "7",    "two_slot_value": "6", "multi_slot_value": "3", "small_value": "3", "why": "allow PIPESTOP MTP draft depth up to 7 on 24 GB 1u and 6 on 24 GB 2u (stays 3 on -np > 2 and <24 GB small cards; =3 kill switch)"},
        {"env": "LLAMA_RTB_GDNSNAP",                  "value": "1",    "single_slot": true, "why": "single pre-span GDN snapshot for copy-first (-np 1 only)"},
        {"env": "LLAMA_SPEC_COPY_FIRST",              "value": "4",    "single_slot": true, "why": "exact copy-first lookup spans (max 4, -np 1 only)"},
        {"env": "LLAMA_SPEC_COPY_FIRST_MIN",          "value": "8",    "single_slot": true, "why": "copy-first trigger match length (-np 1 only)"},
        {"env": "LLAMA_SPEC_COPY_FIRST_SRC",          "value": "all",  "single_slot": true, "why": "search prompt and reply for copy-first matches (-np 1 only)"},
        {"env": "LLAMA_SPEC_COPY_FIRST_START",        "value": "3",    "single_slot": true, "why": "initial copy-first span length (-np 1 only)"},
        {"env": "LLAMA_SPEC_COPY_FIRST_COOL",         "value": "2",    "single_slot": true, "why": "copy-first cooldown rounds after poor span (-np 1 only)"}
      ],
      "watch": [
        {"env": "LLAMA_MOE_CACHE_TIGHT_PACK", "why": "mixed expert counts share a bank group + leftover bytes become slots; token-exact only with prior bonus 0 and CPU split 0, KLD + speed gate pending"},
        {"env": "GGML_CUDA_Q4_QKNR_QWHT",       "why": "Wave 7.2 fused Q plain256 WHT in the QK norm + RoPE kernel: never printed its engaged line in the Wave 7.2 trap or speed arms on the ship config, so it stays opt-in =1 until it engages and passes its =2 check"},
        {"env": "GGML_CUDA_AI5_VERIFY_W2",       "why": "Wave 7.1 AI5 verify W2: opt-in =1 only; about -10% vs baseline and not output-identical (greedy diverged at char 166 and 225 on the two test prompts)"},
        {"env": "GGML_CUDA_AI4_ID_TOKEN_FIRST", "why": "BC-251: gate and up expert matmuls share one activation quantize (_VIEW, _WIDE extend it); exact, gate pending"},
        {"env": "LLAMA_MOE_COPY_DENSE",         "why": "GS12: bridge short gaps in routed expert uploads with one dense copy; exact, gate pending"}
      ],
      "best": {
        "24g": null,
        "small": {"preset": "12qwen4", "args": "", "env": "", "file": "24gb_1m_fs",
                  "evidence": "v0.8.2 small-card Qwen4 presets (8/10/12qwen4 by card)"}
      },
      "best_note": "qwen4exp Super-Stack Wave 7.0 defaults wired (Wave 4 3090 Ti 350 W 6-seed ABBA 100K: 242.97 vs 148.05 tok/s, +64.1%; Wave 6 adds native AmpInt+ Q4_AI4_FAST/HC_AIPREP/MOE_GLU + 0-ULP Q4_AI65_GLU + live LLAMA_DRAFT_HOT_AI + auto LLAMA_PLE_HINT + PLERAM hugepage guard; Wave 7.0 adds 0-ULP GGML_CUDA_Q4_GDNG_BF16 + >24,576 pools / >196K auto deep-ctx QSA/LID threshold)"
    },
)ARCHJSON",
R"ARCHJSON(
    {
      "name": "Nanbeige4.3-3B (looped dense)",
      "structure": {"keys": ["num_loops"], "no_keys": ["expert_count", "ssm.state_size"],
                    "tensors": ["attn_norm", "attn_output", "ffn_norm", "ffn_gate"],
                    "no_tensors": ["post_attention_norm", "post_ffw_norm", "attn_q_norm", "attn_k_norm", "ffn_gate_inp"]},
      "arch": ["nanbeige"],
      "ub": {"ladder": true, "ceiling_24g": 4096, "needs_ctx": false, "batch_24g": 0,
             "why": "generic 24 GB ceiling (same as with no row; no Nanbeige ub sweep yet)"},
      "lean_prompt": {"24g": "auto", "small": "auto", "why": "dense: the MoE-only rule never fires (same as with no row)"},
      "kv": {"type_k": "f16", "type_v": "f16", "why": "engine default (no Nanbeige KV pick yet; SJ-KVaRN 4/4 needs D128 support, row SJKV-D128)"},
      "spec": {"type": "draft-dflash", "model": "Nanbeige4.3-3B-DFlash2-BF16.gguf",
               "model_alt": ["Nanbeige4.3-3B-Dflash2-BF16.gguf", "Nanbeige4.3-3B-DFlash2-Q8_0.gguf", "Nanbeige4.3-3B-Dflash2-Q8_0.gguf"],
               "ngl": 99, "min_gpu_mib": 23552, "single_slot": true, "kill_env": "LLAMA_NANBEIGE_DFLASH2",
               "why": "Jake 12-10 'make nanbiege draft on by default': DFlash 2 drafter beside the model at one slot (the hybrid 4-gram relay rides on it); same as -md <file> --spec-type draft-dflash -ngld 99 (NANBEIGE SPEED3 rental, q8_0 KV + Q8_TC, 100K, 2 seeds: tok/round 3.40 / 2.82, accept 0.651 / 0.592; f16-KV default config gated by ADGATE); 24 GB class only, like the qwen4exp companion (small cards not measured); LLAMA_NANBEIGE_DFLASH2=0 turns it off"},
      "parallel": 1,
      "env_on": [
        {"env": "GGML_CUDA_FATTN_Q8_TC", "off": "0", "legacy_off": true, "why": "q8_0/q4_0 KV decode tensor-core kernel, heads of 128 and 256 (=0 or LLAMA_DEFAULTS=legacy = the vector kernels)"},
        {"env": "LLAMA_ATTN_ROT_DEFAULT", "off": "0", "why": "upstream-style KV rotation for plain quantized KV (default ON in code, kAttnRotDefaultOn since KVROT 12-10; =0 kill switch)"}
      ],
      "apply_env": [],
      "watch": [],
      "best": {"24g": null, "small": null},
      "best_note": "not frozen yet: take the NANBEIGE auto-drafter speed gate config"
    },
)ARCHJSON",
R"ARCHJSON(
    {
      "name": "Muse Glimmer 1.5 30B (UD-IQ4_XS, INT4-Q4_K, 5bpw S4G64 mix)",
      "structure": {"keys": ["attention.sliding_window", "logit_scale", "rope.freq_base_swa"], "no_keys": ["expert_count", "ssm.state_size", "hyper_connection.count", "embedding_length_per_layer_input", "attention.shared_kv_layers"], "tensors": ["post_attention_norm"]},
      "arch": ["muse-glimmer"],
      "veto": ["GGML_CUDA_Q4_AI4_FAST"],
      "shape": {"n_layer": 52, "n_embd": 6656},
      "ub": {"ladder": true, "ceiling_24g": 2048, "needs_ctx": false, "batch_24g": 2048,
             "why": "G15 lane E HP1 12-25 (HOME 3090 Ti 350 W, 95.6K plain prefill, ABBA, 2 reps per arm): ladder ceiling 2048 vs 4096: 5bpw trellis f16 1,723 -> 1,841 tok/s (+6.8%, 4/4 reps above), SJ 4/4 1,684 -> 1,785 (+6.0%), INT4-Q4_K f16 1,434 -> 1,499 (+4.5%), 3072 in between (1,807); at the same 347 W the 4096 rows run at ~1,385 MHz vs ~1,565, peak VRAM -1.2 GiB. Ladder still steps down when 2048 does not fit; LLAMA_UB_CEILING=4096 restores the old ceiling"},
      "lean_prompt": {"24g": "auto", "small": "auto", "why": "dense: the MoE-only rule never fires (same as with no row)"},
      "kv": {"type_k": "sjkvarn4", "type_v": "sjkvarn4", "why": "LLAMA_INK_KV44 engine default: SJ-KVaRN 4/4 on the 13 global layers, F16 SWA cache (kv_sj44 entries below); -ctk f16 -ctv f16 = F16 on every layer"},
      "spec": {"type": "draft-dflash", "model": "dflash-Muse-Glimmer-1.5-30B-ATX-2.0bpw.gguf", "min_gpu_mib": 23552,
               "single_slot": true, "same_shape": true, "plain_only": true, "kill_env": "LLAMA_GLIMMER_DFLASH2", "opt_in": true,
               "why": "the published DFlash 2 drafter beside the model at one slot, as --preset 24glim loads it; the fit counts it and keeps its margin free. Opt-in (LLAMA_GLIMMER_DFLASH2=1) until the card row with and without it passes"},
      "spec_note": "no drafter on its own yet: the DFlash 2 drafter is passed with -md (or LLAMA_GLIMMER_DFLASH2=1 takes the file beside the model); with it, the Glimmer DFlash 2 tune (n-max 7, probabilistic draft, tscale 0.85, cost EMA) is default ON in spec-defaults.cpp. The built-in 64K draft vocab shortlist (auto:glim64h, 8,192 live hot slots, same-type compact draft head; draft 4.21 -> 3.09 ms/round) is default ON with it; LLAMA_GLIMMER_DRAFT_VOCAB=0 or --spec-draft-vocab-map none keeps the full head. Strict mode-biased accept (kappa 3.0) is default ON with the DFlash 2 drafter (64K list: 84.17 -> 90.78 tok/s 6-seed ABBA at 95.6K, 3090 Ti 350 W); --no-spec-mb-mtp keeps exact acceptance",
      "parallel": 1,
      "env_on": [
        {"env": "LLAMA_INK_KV44",            "off": "0", "legacy_off": true, "why": "SJ-KVaRN 4/4 KV cache default for Muse Glimmer (=0 or LLAMA_DEFAULTS=legacy = F16)"},
        {"env": "GGML_CUDA_S4G64_ACT_SHARE", "off": "0", "why": "one D*H64 + A8 writer per shared activation (ffn gate/up), bit-exact (greedy 256/256 tokens identical)"},
        {"env": "GGML_CUDA_AI8H_ACT_SHARE",  "off": "0", "why": "attn_k + attn_v share one rot-quant, bit-exact (whole-model KLD 0.000000 at N=8)"},
        {"env": "LLAMA_DRAFT_HOT_RAW",       "off": "0", "why": "adaptive hot slots stay live on a same-type compact draft head (draft only; out-of-list target tokens 5.70% -> 0.77% with the 64K list)"},
        {"env": "GGML_CUDA_AI4_IGEMM",       "off": "0", "why": "G15PF: AIT4_U2_512 (trellis 5bpw) prefill (N >= 512) on a predecoded-fragment IGEMM (128x128 CTA, 3-stage cp.async), bit-exact vs ai4k::gemm<128> (0 mismatches, 3 shapes): 111.6 -> 152.9 TOPS at 19968x6656x2048; 24 GB-class cards only unless =1 (borrows up to GGML_CUDA_AI4_IGEMM_STRIP_MB=48 of pool scratch)"},
        {"env": "GGML_CUDA_AI65_IGEMM",      "off": "0", "why": "G15PF: AI65NL prefill on the same IGEMM after a fragment decode pass, bit-exact vs gemm_s8_ai65nl_v2 (0 mismatches, 4 shapes): 1.6x at 4096x6656 / 6656x19968 x 2048; 24 GB-class cards only unless =1"},
        {"env": "GGML_CUDA_AI8H_IGEMM",      "off": "0", "why": "G15PF: AI8H prefill (N >= 512, >= 2 CTAs/SM) on an ldmatrix IGEMM straight from the 2112 B units, bit-exact vs k_ai8h_coop (0 mismatches, 5 shapes): 69 -> 90 TOPS at 6656x4096x2048. The three together, HOME 3090 Ti 350 W 95.6K f16 ub 2048 plain prefill: 1,575 -> 1,862 tok/s (+18%); self-KLD vs all three off at ub 2048 (f16, gate3): mean 0.000000, max 0.000063, 99% 0.000037, same top 100%, identical to an off-vs-off run-to-run control and to each kernel alone; decode tg256 unchanged (44.95 vs 44.95, d32768 43.42 vs 43.40)"}
      ],
      "apply_env": [
        {"env": "LLAMA_G15_FUSE",           "value": "1",  "why": "sandwich-norm fusions, bit-identical to the unfused path (-0.25 ms/round); =0 off"},
        {"env": "GGML_CUDA_MMQ_ACT_SHARE",  "value": "1",  "why": "MMQ products under 64 columns share one q8_1 copy of a common activation, exact (-0.23 ms/round on RC6); =0 off"},
        {"env": "LLAMA_KQ_POSMASK",         "value": "1",  "why": "position-descriptor KQ mask where it is smaller than the dense mask, exact; =0 off"},
        {"env": "LLAMA_G15_VERIFY_MMA",     "value": "1",  "ampere_only": true, "why": "P0-Q4K: K-quant / IQ target verify (Q4_K, IQ4_XS, Q3_K, Q5_K, Q6_K, IQ3_S, IQ4_NL; 3..16 columns per type table) on the few-row int8 MMA kernel, the route upstream llama.cpp takes by default; RC2 sent it to tiled MMQ + stream-k fixup (verify 31.1 ms/round vs upstream ~26). KLD vs F32 reference +0.000068 vs RC2 (rounding). No-op on the 5bpw S4G64 file (custom types + Q8_0 head; draft graphs excluded). Speed/KLD evidence: research/p0_q4k_glimmer_fix_report.md; =0 off"},
        {"env": "LLAMA_G15_DRAFT_MMA",      "value": "1",  "ampere_only": true, "why": "DFlash 2 drafter (draft-tagged graphs) K-quant / IQ products on the few-row int8 MMA kernel: draft 4.4 -> 3.4 ms/round; target p untouched (KLD 0 by construction), acceptance -0.005; 3090 300 W 95.6K 6-seed ABBA with the exact GPU top-k: +2.62% INT4-Q4_K (5/6 up), +1.26% UD-IQ4_XS (5/6 up), research/g15_laneD_drafter_topk_report.md; =0 off"},
        {"env": "LLAMA_SPEC_MU_PLAN",       "value": "1",  "why": "MUPLAN: DFlash 2 multi-sequence rounds (2+ slots) share one draft length so every verify is one uniform pass, cost learned from uniform passes; draft lengths only, target sampling unchanged (teacher-forced 4u audit: flags match a plain --spec-draft-n-max change, 0 outside top 20). HOME 3090 Ti 350 W, INT4-Q4_K + DFlash 2, SJ 4/4, ~95K/user, 6-seed ABBA: 4u 188.2 -> 246.6 tok/wall (+31%, 5/6 up), 2u 150.4 -> 173.3 (+15%, 5/6 up); 1u untouched; research/g15_laneE_multiuser_prefill_report.md; =0 off"},
        {"env": "GGML_CUDA_S4G64_VLDG",     "value": "1",  "why": "5bpw S4G64 verify GEMM on the direct-LDG streaming kernel (N=5..16): verify -1.9 ms/round; float sum order only, whole-model self-KLD 0.0009 (int8-activation floor, Jake 12-23 Glimmer bar ~0.0008 rounding-only); =0 off"},
        {"env": "GGML_CUDA_AI_FUSE_GLU",    "value": "1",  "why": "AIT4_U2_512 (trellis 5bpw) gate + up + SwiGLU as one fused verify launch, bit-identical (whole-model KLD 0.000000): verify 27.78 -> 26.85 ms/round at N=8, 95.6K (HOME 3090 Ti 350 W); no-op on S4G64 files; =0 off"},
        {"env": "GGML_CUDA_AI8H_SK_WIDE",   "value": "26", "why": "5bpw AI8H attn_k/attn_v split-K up to 26 (32 -> 208 CTAs); split-K order only, self-KLD 0.00073 (same floor); =0 off"},
        {"env": "GGML_CUDA_AI8H_SK_MINU",   "value": "2",  "why": "with SK_WIDE=26: two 128-K units per split (nsys: AI8H 3.05 -> 2.75 ms/round with ACT_SHARE)"},
        {"env": "GGML_CUDA_AI8H_KV_FUSE",   "value": "1",  "why": "attn_k + attn_v (and attn_q + attn_gate on the 13 AI8H-Q layers) in one segmented AI8H launch + one split-K reduce: verify 26.86 -> 26.57 ms/round; HOME 3090 Ti 350 W 95.6K f16 6-seed ABBA 92.69 -> 93.61 tok/s, +0.99% CI [+0.98, +1.00] 6/6, identical tokens, whole-model KLD 0.000000; =2 (in-kernel reduce) is slower (26.68); =0 off"},
        {"env": "LLAMA_G15_Q4U_S4",                "value": "1",  "sm80_only": true, "q4k_uniform": true, "no_tsplit": true, "why": "Q4_K files whose blocks are uniform per 256 (Meta INT4; a CPU scan decides before load, UD files stay stock): 133 B Q4U layout + m16n8k64.s4 verify GEMM (g15-u4v, 1..32 columns, fused gate + up + SwiGLU); GATE PENDING; =0 off"},
        {"env": "LLAMA_G15_Q4U_S4_COMPACT",        "value": "1",  "sm80_only": true, "q4k_uniform": true, "no_tsplit": true, "why": "Q4U packed while it uploads into a 133 B/block allocation (no 144 B copy resident): peak VRAM -1.1 GiB; =0 off"},
        {"env": "LLAMA_G15_Q4U_S4_PF_STOCK",       "value": "1",  "sm80_only": true, "q4k_uniform": true, "no_tsplit": true, "why": "products over 32 columns rebuild Q4_K and run stock MMQ, so prefill matches the stock path; =0 off"},
        {"env": "LLAMA_G15_Q4U_S4_PF_STOCK_MIN",   "value": "33", "sm80_only": true, "q4k_uniform": true, "no_tsplit": true, "why": "with PF_STOCK: every product over 32 columns takes the stock path (no u8.s8 prefill GEMM)"},
        {"env": "LLAMA_G15_Q4U_S4_SKIP_HEAD",      "value": "1",  "sm80_only": true, "q4k_uniform": true, "no_tsplit": true, "why": "output.weight stays Q4_K: the draft vocab shortlist copies its rows raw (live hot slots)"},
        {"env": "LLAMA_SJKV_GLIM_GLOBAL_ONLY",    "value": "1", "kv_sj44": true, "why": "SJ-KVaRN 4/4 on the 13 global layers only, F16 SWA cache (the single-pass reader below needs it)"},
        {"env": "LLAMA_SJKV_GLIM_HALF",           "value": "1", "kv_sj44": true, "why": "routes the global-only pair128 cache through the half-strip reader instead of the 4x body re-read path"},
        {"env": "LLAMA_SJKV_PAIR_SPLIT",          "value": "0", "kv_sj44": true, "why": "one GQA node per layer for the single-pass reader"},
        {"env": "GGML_SJKVARN_DIRECT_GQA_SPLIT",  "value": "1", "kv_sj44": true, "why": "direct GQA split for the single-pass reader"},
        {"env": "GGML_SJKVARN_GQA16H",            "value": "1", "kv_sj44": true, "why": "single-pass GQA-16 4/4 reader, exact FP32 (mode 1): KLD vs F16 KV 0.000883 vs 0.001371 (global-only old path) / 0.001412 (4/4 all layers), -c 512 -b 8 -ub 8; HOME 3090 Ti 350 W 95.6K 6-seed ABBA vs out-of-box sjkvarn4: 67.22 -> 91.66 tok/s, +36.4% CI [+30.0, +42.8] 6/6, accept 30.1% -> 26.1%"},
        {"env": "GGML_CUDA_INK_SJ_D128_GQA",      "value": "1", "kv_sj44": true, "why": "G15PF: the 13 global layers' SJ 4/4 D128 prefill attention on the GQA-8 tile (cp.async K/V preload) instead of ncols2 1: HOME 3090 Ti 350 W 95.6K plain prefill 1,273 -> 1,506 tok/s (+18%, ub 2048); KLD vs =0 at ub 2048: mean 0.000000, max 0.000058, same top 99.984%, identical to a =0 vs =0 run-to-run control; =0 off"},
        {"env": "LLAMA_DSPARK_DEV_INJECT_SCALED_HEADROOM", "value": "1", "why": "only with a DFlash/DSpark drafter on a 24 GB-class card: the drafter's context-injection buffer (layer_inp_dev) needs 4x its size free (128 MiB min, the flat 512 MiB max) instead of a flat 512 MiB, so a small buffer (-b 512: 65 MiB) stays on the card instead of host copies; RTX 3090, 1M ctx, 12.6K prompts, v0.9.2.1: prefill 1242-1248 -> 1413-1436 tok/s, answers identical; =0 off"}
      ],
      "watch": [
        {"env": "GGML_CUDA_TOPK_THR",          "why": "threshold top-k, exact set and order, -0.15 ms/round (below seed noise): gate pending"},
        {"env": "GGML_CUDA_AI65NL_VLDG",       "why": "MEASURED-NEGATIVE: +0.88 ms/round vs the IMMA verify kernel on the 3090 Ti; re-test at N > 8 or SMEM-bound cards"},
        {"env": "GGML_CUDA_FA_PF_SPLITKV",     "why": "MEASURED-NEGATIVE: -5.3% prefill at ub 4096; re-test at ub <= 512"},
        {"env": "LLAMA_DRAFT_HEAD_Q4",         "why": "Q4_0 compact draft head with live hot slots (instead of q8_0): draft 2.99 -> 2.77 ms/round, peak VRAM -208 MiB, mode-biased accept so tokens differ (not exact). 3090 Ti 350 W 95.6K ABBA vs KV_FUSE head: f16 12 seeds +1.74% CI [-0.48, +3.96] 9/12; sjkvarn4 6 seeds -0.63% CI [-7.03, +5.78] 3/6; expected from draft ms alone ~+0.7%. Not proven: stays opt-in"},
        {"env": "LLAMA_NK_KV_PAD",             "why": "4096 + LLAMA_NK_KV_PAD_MIN=0: engages on the global cache, verify -0.03 ms/round (noise) and not token-identical: neutral on Glimmer 5bpw, not a default"},
        {"env": "GGML_CUDA_Q4_AI4_FAST",       "why": "trellis 5bpw with AI_FUSE_GLU: verify -0.10 ms/round, within screen noise (same arm twice: 0.10); bit-identical (KLD 0.000000); needs a 6-seed ABBA before default"},
        {"env": "GGML_CUDA_AI_FUSE_ACT",       "why": "trellis 5bpw: verify -0.2 ms/round on top of AI_FUSE_GLU, but not bit-identical (KLD 0.000888, max 0.458, top-1 98.9%) and it turns off the G15 sandwich fusion; GGML_CUDA_G15_SW_REG (default on) gives the same -0.2 ms bit-identically. Trade for Jake, not a default"},
        {"env": "GGML_CUDA_NK_Q6K_HEAD",       "why": "MEASURED-NEGATIVE on trellis 5bpw: KLD 0.000000 but verify 27.81 -> 28.93 ms/round and tok/round 2.74 -> 2.57 on both seeds (also moves the drafter head); re-test with the target head only"},
        {"env": "GGML_CUDA_AIT_V8",            "why": "no AIT/AIT5 tensors in the Glimmer files (no engage line): add with GGML_CUDA_AIT_FUSE_ACT=2 only for a future AIT trellis Glimmer file, after an engage check"},
        {"env": "GGML_CUDA_Q8P",               "why": "planar Q8_0: 0 matrices on the 5bpw file (output.weight is claimed by the draft head path): no-op"},
        {"env": "GGML_CUDA_Q4P_EW",            "why": "GDN/QSA elementwise ops only: no such ops in Glimmer, no-op"},
        {"env": "GGML_CUDA_SMALLGEMV",         "why": "K=2048 shapes only: none in Glimmer (K 4096/6656/...), no-op"},
        {"env": "GGML_CUDA_VGEMV_EXP",         "why": "MoE routed experts only: Glimmer is dense, no-op"},
        {"env": "LLAMA_SAMPLER_RESERVE_KEEP",  "why": "changes sched_reserve calls at startup/request start only (6 vs 5), no decode effect on Glimmer"}
      ],
      "best": {
        "24g":   {"preset": "24glim", "args": "", "env": "", "file": "5bpw",
                  "evidence": "the published 24 GB command as a preset"},
        "small": {"preset": "10glim", "args": "", "env": "", "file": "10GB-Compact",
                  "evidence": "the published 10 GB command at 250,112 as a preset (10 GB cards only)"}
      },
      "best_note": "not frozen: HOME 3090 Ti 350 W 5bpw 95.6K 6-seed ABBA, pass 1+2 vs base: f16 KV 78.72 -> 88.23 tok/s, SJ 4/4 74.38 -> 85.43 (with the 64K shortlist + hot tail); wave 2 vs 05e8a036c same protocol: f16 92.69 -> 93.61 (AI8H KV_FUSE, identical tokens), sjkvarn4 67.22 -> 91.66 (SJ global-only/half/GQA stack now auto on 4/4, KLD vs F16 0.001412 -> 0.000883)"
    },
)ARCHJSON",
R"ARCHJSON(
    {
      "name": "Gemma 4 31B",
      "arch": ["gemma4"],
      "shape": {"n_layer": 60, "n_embd": 5376},
      "ub": {"ladder": true, "ceiling_24g": 4096, "needs_ctx": false, "batch_24g": 0,
             "why": "generic 24 GB ceiling (same as with no row; no Gemma ub sweep yet); REL083 105.4 tok/s screen ran it"},
      "lean_prompt": {"24g": "auto", "small": "auto", "why": "dense: the MoE-only rule never fires (same as with no row)"},
      "kv": {"type_k": "sjkvarn4", "type_v": "sjkvarn4",
             "why": "engine default, q8_0 with the MTP draft model at several slots (arg.cpp common_ink_kv44_default, LLAMA_INK_KV44=0 = F16; q8_0 SJ tail = LLAMA_SJKVARN_GEMMA_Q8TAIL): plain run F16 x 4 slots spilled 19/61 layers, 14.1 tok/s; -np 1 SJ 4/4 105.4 tok/s, accept 0.74 (REL083 screen, HOME 3090 Ti 350 W, IQ4_XS, 32K, chat temp 1, 1 run, 512 tok)"},
      "spec": {"type": "draft-mtp", "model": "mtp-gemma-4-31B-it.gguf",
               "model_alt": ["mtp-gemma-4-31B-it-Q8_0.gguf", "mtp-gemma-4-31B-it-BF16.gguf", "mtp-gemma-4-31B-it-Q4_0.gguf"],
               "min_gpu_mib": 23552, "single_slot": true, "same_shape": true, "kill_env": "LLAMA_GEMMA4_MTP",
               "why": "GEMDEF: the gemma4-assistant MTP drafter beside the model at one slot, same as -md <file> (type auto-detected from its metadata); 31B file only (shape), 24 GB class; LLAMA_GEMMA4_MTP=0 or --spec-type none turns it off"},
      "spec_note": "gemma4-assistant drafter shares the trunk KV (no draft window); under -sm tensor it must be fully offloaded for the SJ-KVaRN head split (common.cpp common_sjkv_heads_veto)",
      "parallel": 1,
      "fit_target_mib": 1024,
      "fit_why": "COORD 12-11 headed line (total - 1,024 MiB): with the 300 MiB headless floor the one-slot default fit 213,248 ctx and peaked at 23,946 MiB (HOME 3090 Ti); --fit-target or -c overrides",
      "env_on": [],
      "apply_env": [],
      "watch": [],
      "best": {"24g": null, "small": null},
      "best_note": "one slot (server.cpp, LLAMA_GEMMA4_ONE_SLOT=0 keeps 4 auto slots) + SJ-KVaRN 4/4 + MTP drafter; not frozen until a Gemma speed gate"
    }
  ]
}
)ARCHJSON"
};

bool common_arch_defaults_enabled_from(const char * env_val, bool defaults_legacy) {
    if (env_val && env_val[0] != '\0') {
        return env_val[0] != '0';
    }
    return !defaults_legacy;
}

bool common_arch_defaults_enabled() {
    return common_arch_defaults_enabled_from(getenv("LLAMA_ARCH_DEFAULTS"), ggml_defaults_legacy());
}

static const json & arch_table() {
    static const json t = [] {
        try {
            std::string raw;
            for (const char * part : k_arch_defaults_json_parts) {
                raw += part;
            }
            return json::parse(raw);
        } catch (const std::exception & e) {
            LOG_ERR("arch-defaults: table does not parse: %s\n", e.what());
            return json::object();
        }
    }();
    return t;
}

static const json * arch_row(const std::string & arch) {
    const json & t = arch_table();
    if (arch.empty() || !t.contains("rows") || !llama_arch_byname()) {
        return nullptr;
    }
    for (const auto & row : t["rows"]) {
        for (const auto & a : row["arch"]) {
            if (a.get<std::string>() == arch) {
                return &row;
            }
        }
    }
    return nullptr;
}

// the header has the row's structure: every key (integers: not 0) and block tensor it lists, none of its no_keys
static bool header_has_structure(const gguf_context * gguf, const std::string & arch, const json & st) {
    auto has_key = [&](const std::string & suffix) {
        const int64_t id = gguf_find_key(gguf, (arch + "." + suffix).c_str());
        if (id < 0) {
            return false;
        }
        switch (gguf_get_kv_type(gguf, id)) {
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(gguf, id) != 0;
            case GGUF_TYPE_INT32:  return gguf_get_val_i32(gguf, id) != 0;
            default:               return true;
        }
    };
    for (const auto & k : st["keys"]) {
        if (!has_key(k.get<std::string>())) {
            return false;
        }
    }
    for (const auto & k : st["no_keys"]) {
        if (has_key(k.get<std::string>())) {
            return false;
        }
    }
    std::set<std::string> kinds; // "blk.12.ssm_beta.weight" -> "ssm_beta"
    const int64_t n_tensors = gguf_get_n_tensors(gguf);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(gguf, i);
        const size_t a = name.rfind("blk.", 0) == 0 ? name.find('.', 4) : std::string::npos;
        if (a != std::string::npos) {
            kinds.insert(name.substr(a + 1, name.find('.', a + 1) - a - 1));
        }
    }
    for (const auto & t : st.value("no_tensors", std::vector<std::string>())) {
        if (kinds.count(t) > 0) {
            return false;
        }
    }
    for (const auto & t : st["tensors"]) { // "a|b" = either name
        std::stringstream alts(t.get<std::string>());
        bool found = false;
        for (std::string alt; std::getline(alts, alt, '|');) {
            found = found || kinds.count(alt) > 0;
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

std::string common_arch_family_of_header(const gguf_context * gguf, const std::string & arch, const std::string * builder) {
    const char * env = getenv("LLAMA_ARCH_TWIN");
    const std::string off = env ? env : "";
    if (!gguf || arch.empty() || !llama_arch_byname() || arch_row(arch) || !arch_table().contains("rows") || off == "0" || off == "off" || off == "false" ||
            off == "no") {
        return arch;
    }
    const std::string family = builder ? *builder : llama_arch_graph_family(arch);
    if (family == arch) {
        return arch; // its own graph builder: a switch measured on another graph is not known to be safe here
    }
    std::string twin;
    for (const auto & row : arch_table()["rows"]) {
        if (!row.contains("structure") || !header_has_structure(gguf, arch, row["structure"])) {
            continue;
        }
        const std::string name = row["arch"][0].get<std::string>();
        if (!family.empty() && family != name) {
            continue;
        }
        if (!twin.empty()) {
            return arch; // two rows fit: no pick
        }
        twin = name;
    }
    if (twin.empty()) {
        return arch;
    }
    static std::set<std::string> logged;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (logged.insert(arch).second) {
        LOG_WRN("arch-defaults: architecture '%s' has no defaults of its own; it has the structure of '%s' and takes its defaults "
                "(LLAMA_ARCH_TWIN=0 turns this off)\n", arch.c_str(), twin.c_str());
    }
    return twin;
}

bool common_arch_small_card_auto(const std::string & arch) {
    const json * row = arch_row(arch);
    return row && row->value("small_card_auto", false);
}

std::vector<std::string> common_arch_table_names() {
    std::vector<std::string> names;
    for (const auto & row : arch_table()["rows"]) {
        for (const auto & a : row["arch"]) {
            names.push_back(a.get<std::string>());
        }
    }
    return names;
}

std::string common_arch_memory_family(const std::string & arch, const std::string & family, uint32_t n_block,
        uint32_t n_nextn, uint32_t n_embd) {
    int32_t want_layer = 0, want_embd = 0;
    std::string name;
    if (arch == family) {
        return family;
    }
    const bool same = common_arch_shape(family, want_layer, want_embd, name) && (int32_t) n_embd == want_embd &&
            ((int32_t) n_block == want_layer || (int32_t) (n_block - n_nextn) == want_layer);
    return same ? family : arch;
}

std::string common_arch_memory_of_model(const std::string & path) {
    if (path.empty()) {
        return {};
    }
    const common_gguf_info info = common_get_gguf_info(path);
    return common_arch_memory_family(info.arch, info.family, info.n_layer, info.n_layer_nextn, info.n_embd);
}

std::string common_arch_of_model(const std::string & path) {
    static std::mutex mu;
    static std::map<std::string, std::string> cache;
    if (path.empty()) {
        return {};
    }
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(path);
    if (it != cache.end()) {
        return it->second;
    }
    std::string arch = common_get_gguf_info(path).family;
    cache[path] = arch;
    return arch;
}

std::string common_draft_file_error(const common_params & params) {
    const auto & d = params.speculative.draft;
    if (d.named_file.empty() || d.mparams.path != d.named_file) {
        return {};
    }
    // --spec-type none, or copy drafts only: the file is not loaded, the server says so and starts
    if ((params.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_TYPE) != 0 &&
            std::none_of(params.speculative.types.begin(), params.speculative.types.end(), [](common_speculative_type t) {
                return t >= COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE && t <= COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
            })) {
        return {};
    }
    std::error_code ec;
    if (std::filesystem::is_directory(d.named_file, ec)) {
        return {}; // a model folder: the loader checks it
    }
    if (!std::ifstream(d.named_file, std::ios::binary)) {
        return "it cannot be opened";
    }
    if (std::filesystem::path(d.named_file).extension() == ".gguf" && common_arch_of_model(d.named_file).empty()) {
        return "it is not a complete GGUF model";
    }
    return {};
}

size_t common_arch_min_gpu_total_mib(const common_params & params) {
    if (const auto & sim = common_card_preset_test_gpus_get(); !sim.empty()) {
        return *std::min_element(sim.begin(), sim.end());
    }
    std::vector<ggml_backend_dev_t> gpus;
    auto push_gpu = [&](ggml_backend_dev_t dev) {
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            return;
        }
        gpus.push_back(dev);
    };
    if (!params.devices.empty()) {
        for (auto * dev : params.devices) {
            if (dev == nullptr) {
                break;
            }
            push_gpu(dev);
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            push_gpu(ggml_backend_dev_get(i));
        }
    }
    if (params.split_mode == LLAMA_SPLIT_MODE_NONE && params.main_gpu >= 0 && (size_t) params.main_gpu < gpus.size()) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(gpus[(size_t) params.main_gpu], &free, &total);
        return total >> 20;
    }
    size_t min_total = 0;
    for (ggml_backend_dev_t dev : gpus) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        min_total = min_total ? std::min(min_total, total) : total;
    }
    return min_total >> 20;
}

static size_t g_test_gpu_mib = (size_t) -1; // tests only: the GPU memory to decide with

static const char * card_class(const common_params & params) {
    if (!params.card_preset.empty() && !string_starts_with(params.card_preset, "24")) {
        return "small";
    }
    const size_t mib = g_test_gpu_mib != (size_t) -1 ? g_test_gpu_mib : common_arch_min_gpu_total_mib(params);
    return mib >= 23552 ? "24g" : "small";
}

int32_t common_arch_ub_ceiling_24g(const std::string & arch, bool * needs_ctx) {
    const json * row = arch_row(arch);
    if (needs_ctx) {
        *needs_ctx = row ? (*row)["ub"].value("needs_ctx", false) : false;
    }
    if (arch == "nemochonk" && ggml_defaults_legacy()) {
        return 2048;
    }
    return row ? (*row)["ub"].value("ceiling_24g", 4096) : 4096;
}

// fork (UBALL): ub.preset_caps {"<preset>": rows}: this model's peak ub on that card preset (0 = no row: the preset's cap)
int32_t common_arch_preset_ub_cap(const std::string & arch, const std::string & preset) {
    const json * row = arch_row(arch);
    if (!row || !(*row)["ub"].contains("preset_caps") || !(*row)["ub"]["preset_caps"].is_object()) {
        return 0;
    }
    const json & caps = (*row)["ub"]["preset_caps"];
    return caps.contains(preset) && caps[preset].is_number_integer() ? caps[preset].get<int32_t>() : 0;
}

int32_t common_arch_batch_24g(const std::string & arch) {
    const json * row = arch_row(arch);
    return row ? (*row)["ub"].value("batch_24g", 0) : 0;
}

bool common_arch_shape(const std::string & arch, int32_t & n_layer, int32_t & n_embd, std::string & name) {
    const json * row = arch_row(arch);
    if (!row || !row->contains("shape")) {
        return false;
    }
    n_layer = (*row)["shape"].value("n_layer", 0);
    n_embd  = (*row)["shape"].value("n_embd", 0);
    name    = row->value("name", arch);
    return n_layer > 0 && n_embd > 0;
}

bool common_arch_model_matches_shape(const std::string & arch, const std::string & model_path) {
    int32_t n_layer = 0, n_embd = 0;
    std::string name;
    if (arch.empty() || !common_arch_shape(arch, n_layer, n_embd, name)) {
        return false;
    }
    const common_gguf_info info = common_get_gguf_info(model_path);
    return info.arch == arch && (int32_t) info.n_layer == n_layer && (info.n_embd == 0 || (int32_t) info.n_embd == n_embd);
}

bool common_gemma4_one_slot_default(const common_params & params) {
    if (params.model.path.empty() || params.embedding || params.kv_stream_arena_mib != 0 ||
            !common_arch_model_matches_shape("gemma4", params.model.path)) {
        return false;
    }
    // server auto slots: -1 before tools/server/server.cpp resolves them, or the 4 it picked before the model path was
    // known (-hf download); a 4 from -np or LLAMA_ARG_N_PARALLEL is the user's
    const bool auto_slots = params.n_parallel < 0 ||
            (params.n_parallel == common_params::n_parallel_auto_slots && !params.n_parallel_explicit &&
             common_get_env("LLAMA_ARG_N_PARALLEL").empty());
    if (!auto_slots) {
        return params.n_parallel <= 1; // -np 1 or a one-sequence tool
    }
    if (ggml_defaults_legacy()) {
        return false; // legacy: the server opens 4 auto slots
    }
    // the same conditions as the one-slot arch default in tools/server/server.cpp
    if (params.n_parallel_explicit || params.kv_unified_set || !params.slot_ctx.empty() || params.kv_unified_per_slot > 0) {
        return false;
    }
    std::string v = common_get_env("LLAMA_GEMMA4_ONE_SLOT");
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return !(v == "0" || v == "off" || v == "false" || v == "no");
}

bool common_drafter_shares_kv_of_slots(const common_params & params) {
    // SJ-KVaRN has one stream per slot and the drafter reads the stream of its slot; only a head-split cache (-sm tensor) takes one slot, and
    // LLAMA_SJMTP=0 refuses the drafter over SJ-KVaRN altogether
    const char * sjmtp = getenv("LLAMA_SJMTP"); // read as in llama_kv_cache_iswa: set but empty counts as 0
    const bool refused = params.split_mode == LLAMA_SPLIT_MODE_TENSOR || (sjmtp != nullptr && atoi(sjmtp) == 0);
    return refused && params.speculative.has_dft() && common_server_default_slots(params, ggml_defaults_legacy()) > 1 &&
            common_arch_of_model(params.speculative.draft.mparams.path) == "gemma4-assistant" &&
            common_arch_of_model(params.model.path) == "gemma4";
}

int32_t common_arch_fit_target_mib(const std::string & arch) {
    const json * row = arch_row(arch);
    return row && common_arch_defaults_enabled() ? row->value("fit_target_mib", 0) : 0;
}

std::string common_arch_best_preset(const std::string & arch, bool card_24g) {
    const json * row = arch_row(arch);
    if (!row || !row->contains("best")) {
        return {};
    }
    const json & best = (*row)["best"][card_24g ? "24g" : "small"];
    return best.is_object() ? best.value("preset", "") : "";
}

// env names that were set before the table applied anything (user, launcher or card preset)
static std::set<std::string> & env_preset() {
    static std::set<std::string> s;
    return s;
}
static std::set<std::string> & env_by_table() {
    static std::set<std::string> s;
    return s;
}
// set by common_arch_base_drafter_apply(), undone by common_arch_base_drafter_revert()
static std::set<std::string> & env_drafter_early() {
    static std::set<std::string> s;
    return s;
}

bool common_arch_defaults_env_is_user(const char * name) {
    if (name == nullptr || name[0] == '\0') {
        return false;
    }
    return env_preset().count(name) != 0 || (getenv(name) != nullptr && env_by_table().count(name) == 0);
}

size_t common_arch_target_gpu_count(const common_params & params) {
    std::vector<ggml_backend_dev_t> rpc_devs;
    std::vector<ggml_backend_dev_t> gpu_devs;
    bool has_igpu = false;
    auto push_unique = [](std::vector<ggml_backend_dev_t> & list, ggml_backend_dev_t dev) {
        if (std::find(list.begin(), list.end(), dev) == list.end()) {
            list.push_back(dev);
        }
    };
    if (!params.devices.empty()) {
        for (ggml_backend_dev_t dev : params.devices) {
            if (dev == nullptr) {
                break;
            }
            const auto t = ggml_backend_dev_type(dev);
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                push_unique(gpu_devs, dev);
            }
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto t = ggml_backend_dev_type(dev);
            if (t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                has_igpu = true;
                continue;
            }
            if (t != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (reg && std::strcmp(ggml_backend_reg_name(reg), "RPC") == 0) {
                push_unique(rpc_devs, dev);
                continue;
            }
            ggml_backend_dev_props props = {};
            ggml_backend_dev_get_props(dev, &props);
            const bool duplicate = std::any_of(gpu_devs.begin(), gpu_devs.end(), [&](ggml_backend_dev_t ex) {
                ggml_backend_dev_props ex_props = {};
                ggml_backend_dev_get_props(ex, &ex_props);
                return props.device_id && ex_props.device_id && std::strcmp(props.device_id, ex_props.device_id) == 0;
            });
            if (!duplicate) {
                gpu_devs.push_back(dev);
            }
        }
    }
    const size_t total = rpc_devs.size() + (!gpu_devs.empty() ? gpu_devs.size() : (has_igpu ? 1u : 0u));
    if (total == 0) {
        return 0;
    }
    return params.split_mode == LLAMA_SPLIT_MODE_NONE ? 1u : total;
}

static void note_env(const std::string & name) {
    // a base entry applied before the drafter was chosen is already a table value, not the user's
    if (getenv(name.c_str()) && !env_by_table().count(name)) {
        env_preset().insert(name);
    }
}

static const json * spec_row_for_run(const json * row, const common_params & params);

// T20-FIXES: is the running drafter the one this spec row's env list was measured for? Old rule: the row's own file
// beside the main model. A row that names "env_drafter_key" is decided by what the drafter file IS instead: a GGUF
// of general.architecture "dflash" that carries that metadata key (DSpark f_rnn rows: dflash.dspark.markov_rank as UINT32 > 0, the
// same key common/speculative.cpp uses to turn the f_rnn context on), wherever it sits and whatever it is called.
// LLAMA_ARCH_DRAFTER_BY_PATH=1 restores the path-only rule.
static bool gguf_has_arch_key(const std::string & path, const std::string & want_arch, const std::string & key) {
    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (!g) {
        return false;
    }
    const int64_t aid = gguf_find_key(g, "general.architecture");
    // the key must be a UINT32 rank above 0 (the graph reads it as uint32 and builds the Markov head only for rank > 0)
    const int64_t kid = gguf_find_key(g, key.c_str());
    const bool ok = aid >= 0 && gguf_get_kv_type(g, aid) == GGUF_TYPE_STRING && want_arch == gguf_get_val_str(g, aid) &&
                    kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_UINT32 && gguf_get_val_u32(g, kid) > 0;
    gguf_free(g);
    return ok;
}

static bool spec_drafter_is_row_drafter(const json & s, const common_params & params) {
    const std::string dpath = params.speculative.draft.mparams.path;
    const std::string key   = s.value("env_drafter_key", "");
    const char * by_path    = getenv("LLAMA_ARCH_DRAFTER_BY_PATH");
    if (!key.empty() && !(by_path && by_path[0] == '1')) {
        return !dpath.empty() && gguf_has_arch_key(dpath, s.value("env_drafter_arch", "dflash"), key);
    }
    // the running drafter must be the row's own file (another drafter of the same type gets nothing)
    common_arch_spec_default d;
    d.model     = s.value("model", "");
    d.model_alt = s.value("model_alt", std::vector<std::string>());
    const std::string want = common_arch_spec_default_file(d, params.model.path);
    std::error_code ec;
    return !(want.empty() || !std::filesystem::equivalent(want, dpath, ec) || ec);
}

// test hook: a fixed total-GPU-memory figure (MiB) for the spec env gate; SIZE_MAX = use the real devices
void common_arch_test_set_gpu_mib(size_t mib) { g_test_gpu_mib = mib; }

bool common_frnn_dev_direct_ok(bool pending_valid, size_t n_rows, size_t n_row_seqs) {
    return pending_valid && n_rows > 0 && n_row_seqs == 0;
}
static size_t spec_env_gpu_mib(const common_params & params) {
    return g_test_gpu_mib != (size_t) -1 ? g_test_gpu_mib : common_arch_min_gpu_total_mib(params);
}

// the spec row's env list when its drafter (same type, same file) is the one this run uses; else nullptr.
// `killed` (optional) is set when the list's kill switch is 0: the caller then sets nothing.
static const json * spec_env_for_run(const json * row, const common_params & params, bool * killed = nullptr) {
    if (killed) {
        *killed = false;
    }
    const json * s = spec_row_for_run(row, params);
    if (!s || !s->contains("env") || !params.speculative.has_dft()) {
        return nullptr;
    }
    if (spec_env_gpu_mib(params) < s->value("min_gpu_mib", (size_t) 0)) {
        return nullptr;
    }
    if (!spec_drafter_is_row_drafter(*s, params)) {
        return nullptr;
    }
    const std::string type = s->value("type", "");
    bool type_runs = false;
    for (auto t : params.speculative.types) {
        type_runs = type_runs || (t != COMMON_SPECULATIVE_TYPE_NONE && common_speculative_type_to_str(t) == type);
    }
    if (!type_runs) {
        return nullptr;
    }
    const std::string kill = s->value("env_kill", "");
    const char * k = kill.empty() ? nullptr : getenv(kill.c_str());
    if (killed) {
        *killed = k && strcmp(k, "0") == 0;
    } else if (k && strcmp(k, "0") == 0) {
        return nullptr;
    }
    return &(*s)["env"];
}

static std::string apply_env_value(const json & e, const common_params & params) {
    if (std::strcmp(card_class(params), "small") == 0 && e.contains("small_value")) {
        return e["small_value"].get<std::string>();
    }
    if (params.n_parallel == 2 && e.contains("two_slot_value")) {
        return e["two_slot_value"].get<std::string>();
    }
    if (params.n_parallel > 1 && e.contains("multi_slot_value")) {
        return e["multi_slot_value"].get<std::string>();
    }
    return e["value"].get<std::string>();
}

// test hook: pretend the GPUs are Ampere CUDA cards, this many of them (0 = probe the real devices)
static int g_test_ampere_cards = 0;
void common_arch_test_set_ampere(int cards) { g_test_ampere_cards = cards; }

static bool & arch_defaults_done() {
    static bool done = false;
    return done;
}

void common_arch_defaults_rearm() {
    arch_defaults_done() = false;
    env_preset().clear();
    env_by_table().clear();
    env_drafter_early().clear();
    common_q4s_pipestop::refresh(); // the early apply refreshed it from the table env; read the restored env again
}

struct common_runtime_caps {
    std::string arch;
    uint32_t    n_layer_nextn       = 0;
    uint32_t    indexer_top_k       = 0;
    uint32_t    hc_streams          = 0;
    uint32_t    n_vocab             = 0;
    uint32_t    n_expert            = 0;
    uint32_t    n_swa               = 0;
    uint32_t    head_k              = 0;
    uint32_t    head_v              = 0;
    bool        is_recurrent        = false; // <arch>.ssm.state_size
    bool        is_latent           = false; // <arch>.moe_latent_size or expert_latent_length
    bool        has_compress_ratios = false;
    bool        has_gdp_r3          = false;
    bool        single_slot         = true;
    bool        single_card         = true;
    bool        is_tensor_split     = false;
    bool        card_24g            = false;
    bool        all_cuda            = false;
    bool        all_sm80_plus       = false;
    bool        all_ampere          = false; // sm_80..sm_88
    bool        all_sm86            = false;
};

static common_runtime_caps probe_runtime_caps(const common_params & params) {
    common_runtime_caps caps;
    if (!params.model.path.empty()) {
        const common_gguf_info info = common_get_gguf_info(params.model.path);
        caps.arch                = info.family;
        caps.n_layer_nextn       = info.n_layer_nextn;
        caps.indexer_top_k       = info.indexer_top_k;
        caps.hc_streams          = info.hc_streams;
        caps.n_vocab             = info.n_vocab;
        caps.n_expert            = info.n_expert;
        caps.n_swa               = info.n_swa;
        caps.head_k              = info.head_k;
        caps.head_v              = info.head_v;
        caps.is_recurrent        = info.has_ssm_state;
        caps.is_latent           = info.has_latent;
        caps.has_compress_ratios = info.has_compress_ratios;
        caps.has_gdp_r3          = (info.family == "nemochonk");
    }
    caps.single_slot     = params.n_parallel == 1;
    caps.is_tensor_split = params.split_mode == LLAMA_SPLIT_MODE_TENSOR;
    caps.single_card     = common_arch_target_gpu_count(params) <= 1;
    caps.card_24g        = std::strcmp(card_class(params), "24g") == 0;

    std::vector<ggml_backend_dev_t> target_gpus;
    auto push_unique = [&](ggml_backend_dev_t dev) {
        if (std::find(target_gpus.begin(), target_gpus.end(), dev) == target_gpus.end()) {
            target_gpus.push_back(dev);
        }
    };
    if (!params.devices.empty()) {
        for (ggml_backend_dev_t dev : params.devices) {
            if (dev == nullptr) {
                break;
            }
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                push_unique(dev);
            }
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (reg && std::strcmp(ggml_backend_reg_name(reg), "RPC") == 0) {
                continue;
            }
            ggml_backend_dev_props props = {};
            ggml_backend_dev_get_props(dev, &props);
            const bool dup = std::any_of(target_gpus.begin(), target_gpus.end(), [&](ggml_backend_dev_t ex) {
                ggml_backend_dev_props ep = {};
                ggml_backend_dev_get_props(ex, &ep);
                return props.device_id && ep.device_id && std::strcmp(props.device_id, ep.device_id) == 0;
            });
            if (!dup) {
                target_gpus.push_back(dev);
            }
        }
        if (params.split_mode == LLAMA_SPLIT_MODE_NONE && !target_gpus.empty()) {
            const size_t idx = (params.main_gpu >= 0 && (size_t) params.main_gpu < target_gpus.size())
                    ? (size_t) params.main_gpu : 0u;
            target_gpus = { target_gpus[idx] };
        }
    }

    if (!target_gpus.empty()) {
        bool all_cuda = true;
        bool all_sm80   = true;
        bool all_ampere = true;
        bool all_sm86   = true;
        const ggml_moe_cache_config zero_cfg = {};
        for (ggml_backend_dev_t dev : target_gpus) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            const bool is_cuda = reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
            all_cuda = all_cuda && is_cuda;
            if (!is_cuda) {
                all_sm80   = false;
                all_ampere = false;
                all_sm86   = false;
                continue;
            }
            const ggml_moe_cache_api api = ggml_moe_cache_get(reg);
            ggml_moe_cache_device_caps dcaps = {};
            if (api.query_device && api.query_device(dev, &zero_cfg, &dcaps) && dcaps.compute_capability > 0) {
                all_sm80   = all_sm80 && (dcaps.compute_capability >= 800);
                all_ampere = all_ampere && (dcaps.compute_capability >= 800 && dcaps.compute_capability < 890);
                all_sm86   = all_sm86 && (dcaps.compute_capability == 860);
            } else {
                all_sm80   = false;
                all_ampere = false;
                all_sm86   = false;
            }
        }
        caps.all_cuda      = all_cuda;
        caps.all_sm80_plus = all_cuda && all_sm80;
        caps.all_ampere    = all_cuda && all_ampere;
        caps.all_sm86      = all_cuda && all_sm86;
    }
    if (g_test_ampere_cards > 0) {
        caps.all_cuda = caps.all_sm80_plus = caps.all_ampere = caps.all_sm86 = true;
        caps.single_card = g_test_ampere_cards == 1;
    }
    return caps;
}

static bool env_explicitly_zero(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && v[0] != '\0' && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

// The user (or a preset, or a row before us) has a value for this switch, under its own name or the alias its reader takes.
static bool env_is_set(const std::string & name) {
    if (getenv(name.c_str())) {
        return true;
    }
    // the window's alias turned off: its reader looks at LLAMA_Q4S_WIN first, so a table value there would win
    if (name == "LLAMA_Q4S_WIN" && env_explicitly_zero("GGML_CUDA_Q4S_WIN")) {
        return true;
    }
    const char * alias = name == "GGML_CUDA_Q4P_MU" ? getenv("LLAMA_Q4P_MU") : nullptr;
    return alias != nullptr && alias[0] != '\0';
}

// Opt-in switch: set and not 0/off/false/no.
static bool env_explicitly_on(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "no") != 0;
}

bool common_arch_nano_da_anyctx() {
    return env_explicitly_on("LLAMA_NANO_DA_ANYCTX");
}

static bool mtp_draft_ahead_pair_killed() {
    return env_explicitly_zero("LLAMA_MTP_DRAFT_AHEAD") ||
           env_explicitly_zero("LLAMA_MTP_AHEAD_EXACT_PQ") ||
           env_explicitly_zero("LLAMA_MTP_GPU_VERIFY");
}

// Rows flagged "q4k_uniform" need every Q4_K weight of the model (and of the drafter, if it has any) to hold one (scale, min)
// pair per 256 block: the compact 133 B Q4U layout is sized before the weights load, so this is decided by a CPU scan first.
static bool q4k_uniform_files(const common_params & params) {
    static int verdict = -1;
    if (verdict < 0) {
        const int nt = (int) std::max(1u, std::min(4u, std::thread::hardware_concurrency() / 2));
        std::string why_t, why_d = "no drafter";
        const int t = common_g15_q4k_uniform_scan(params.model.path, nt, &why_t);
        int d = 2;
        if (t == 1 && !params.speculative.draft.mparams.path.empty()) {
            d = common_g15_q4k_uniform_scan(params.speculative.draft.mparams.path, nt, &why_d);
        }
        verdict = (t == 1 && (d == 1 || d == 2)) ? 1 : 0;
        LOG_INF("arch-defaults: Q4_K uniform-per-256 scan: %s (model: %s; drafter: %s)\n",
                verdict ? "yes, compact Q4U eligible" : "no", why_t.c_str(), why_d.c_str());
    }
    return verdict == 1;
}

// structure tags of an entry's "needs" / "not" lists, read from the file header
static bool header_has_tag(const common_runtime_caps & caps, const std::string & tag) {
    if (tag == "moe")          return caps.n_expert > 0;
    if (tag == "mtp1")         return caps.n_layer_nextn == 1;
    if (tag == "window")       return caps.n_swa > 0;
    if (tag == "recurrent")    return caps.is_recurrent;
    if (tag == "latent")       return caps.is_latent;
    if (tag == "hc")           return caps.hc_streams > 0;
    if (tag == "sparse_index") return caps.indexer_top_k > 0;
    if (tag == "d128")         return caps.head_k == 128 && caps.head_v == 128;
    if (tag == "d256")         return caps.head_k == 256 && caps.head_v == 256;
    GGML_ABORT("arch-defaults: unknown structure tag '%s'", tag.c_str());
}

// test hook: stands in for the library's lookup (no test header can carry a tokenizer the binary has a list for)
static bool (*g_test_draft_list)(const gguf_context *, const char *, bool) = llama_draft_list_known;
void common_arch_test_set_draft_list(bool (*known)(const gguf_context *, const char *, bool)) {
    g_test_draft_list = known ? known : llama_draft_list_known;
}

// whether the MTP draft context of this start gets a draft word list. Read from the model file's metadata, once per file.
static bool draft_list_in_use(const common_params & params) {
    const std::string & vmap = params.speculative.draft.vocab_map;
    // unset counts as on: the base sets it in the same pass, under conditions no stricter than the depth's
    const char * tok = getenv("LLAMA_DRAFT_LIST_TOKENIZER");
    const bool by_tokenizer = tok == nullptr || tok[0] == '\0' || atoi(tok) == 1;
    std::error_code ec_size, ec_time;
    const auto size = std::filesystem::file_size(params.model.path, ec_size);
    const auto time = std::filesystem::last_write_time(params.model.path, ec_time);
    const std::string key = std::to_string((uintptr_t) g_test_draft_list) + '\n' + params.model.path + '\n' + vmap + '\n' + (by_tokenizer ? "1" : "0") + '\n' +
            std::to_string(ec_size ? 0 : (uint64_t) size) + '\n' +
            std::to_string(ec_time ? 0 : (int64_t) time.time_since_epoch().count());
    static std::mutex mutex;
    static std::map<std::string, bool> known;
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = known.find(key);
    if (it != known.end()) {
        return it->second;
    }
    gguf_context_ptr meta(llama_model_load_metadata(params.model.path.c_str()));
    const bool res = g_test_draft_list(meta.get(), vmap.c_str(), by_tokenizer);
    known.emplace(key, res);
    return res;
}

static bool apply_env_entry_skipped(
        const json & e, const common_params & params, const common_runtime_caps & caps,
        uint32_t effective_ctx, std::string * reason_out = nullptr) {
    auto skip = [&](const char * why) -> bool {
        if (reason_out) {
            *reason_out = why;
        }
        return true;
    };
    if (e.value("cap_default", false) && ggml_defaults_legacy()) {
        return skip("LLAMA_DEFAULTS=legacy");
    }
    if (e.value("single_slot", false) && !caps.single_slot) {
        return skip("single-slot only (-np > 1)");
    }
    if (e.value("single_card", false) && !caps.single_card) {
        return skip("single-card only (multi-GPU)");
    }
    if (e.value("small_skip", false) && !caps.card_24g) {
        return skip("24 GB only (skipped on small card)");
    }
    if (e.value("no_tsplit", false) && caps.is_tensor_split) {
        return skip("layer-split only (skipped under -sm tensor)");
    }
    if (e.value("sm80_only", false) && !caps.all_sm80_plus) {
        return skip("sm_80+ CUDA only");
    }
    if (e.value("ampere_only", false) && !caps.all_ampere) {
        return skip("Ampere (sm_80..sm_88) CUDA only");
    }
    if (e.value("sm86_only", false) && !caps.all_sm86) {
        return skip("sm_86 CUDA only");
    }
    if (e.value("kv_sj44", false) && !(params.sj_kvarn_bits_k == 4 && params.sj_kvarn_bits_v == 4)) {
        return skip("SJ-KVaRN 4/4 KV only");
    }
    if (e.value("q4k_uniform", false) && !q4k_uniform_files(params)) {
        return skip("Q4_K weights not uniform per 256 block (or no Q4_K)");
    }
    // a candidate base entry runs only with its own gate on, so it can be tested alone
    if (const std::string gate = e.value("gate", ""); !gate.empty() && !env_explicitly_on(gate.c_str())) {
        return skip(("candidate, off without " + gate + "=1").c_str());
    }
    for (const auto & t : e.value("needs", std::vector<std::string>())) {
        if (!header_has_tag(caps, t)) {
            return skip(("needs structure: " + t).c_str());
        }
    }
    for (const auto & t : e.value("not", std::vector<std::string>())) {
        if (header_has_tag(caps, t)) {
            return skip(("not on structure: " + t).c_str());
        }
    }
    // the settings of the draft pass of the model's own next-token layer: only where that layer is what drafts
    if (e.value("builtin_head", false)) {
        const auto & spec = params.speculative;
        const bool mtp = std::any_of(spec.types.begin(), spec.types.end(), [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
        });
        const bool embed = params.embedding ||
                (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE);
        if (!mtp || spec.has_dft() || embed) {
            return skip("the built-in next-token layer is not the drafter");
        }
    }
    if (e.value("no_user_min_depth", false) &&
            (params.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE)) {
        return skip("--spec-draft-n-min-adaptive given");
    }
    // depth that only pays with the compact draft head: the word list is judged here, before anything depends on the depth
    if (e.value("needs_draft_list", false) && !draft_list_in_use(params)) {
        return skip("no draft word list for this tokenizer");
    }
    // the conditions of the by-name rule that lifts the same prompt-batch cut
    if (e.value("plain_start", false)) {
        const size_t mib = g_test_gpu_mib != (size_t) -1 ? g_test_gpu_mib : common_arch_min_gpu_total_mib(params);
        if (params.n_ctx <= 0 || params.replicas == 1 || mib >= 30720) {
            return skip("needs -c, no replicas and a card under 30 GiB");
        }
        bool offload = params.n_cpu_moe_auto || params.no_kv_offload || !common_get_env("LLAMA_MOE_ARENA").empty() ||
                (params.n_gpu_layers >= 0 && !params.model.path.empty() &&
                 (uint32_t) params.n_gpu_layers <= common_get_gguf_info(params.model.path).n_layer);
        for (const auto & tbo : params.tensor_buft_overrides) {
            offload = offload || tbo.pattern != nullptr;
        }
        if (offload) {
            return skip("something is kept off the GPU");
        }
    }
    const uint32_t max_ctx = e.value("max_ctx", (uint32_t) 0);
    // LLAMA_NANO_DA_ANYCTX=1 (default off): the reserved-context bound does not apply to the paired draft-ahead trio on nemochonk
    // (its scratch follows the live n_kv, not -c); the below-24 GB guard stays.
    const bool da_anyctx = caps.arch == "nemochonk" && env_explicitly_on("LLAMA_NANO_DA_ANYCTX") &&
            e.value("paired_group", "") == "mtp_draft_ahead";
    if (max_ctx > 0 && effective_ctx > max_ctx && !da_anyctx) {
        return skip("context > 160K guard");
    }
    const std::string pg = e.value("paired_group", "");
    if (pg == "mtp_draft_ahead") {
        if (!caps.all_cuda) {
            return skip("CUDA only");
        }
        if (caps.n_layer_nextn != 1) {
            return skip("single-block MTP only");
        }
        if (mtp_draft_ahead_pair_killed()) {
            return skip("paired MTP draft-ahead trio disabled by kill switch");
        }
    }
    const std::string name = e["env"].get<std::string>();
    if (name == "LLAMA_NANO_DRAFT_SHORTLIST" && e.value("cap_default", false)) {
        if (env_explicitly_zero("LLAMA_NANO_SHORTLIST_FORCE")) {
            return skip("LLAMA_NANO_SHORTLIST_FORCE=0 kill switch");
        }
        if (caps.n_layer_nextn != 1 || (caps.n_vocab > 0 && caps.n_vocab <= 65536)) {
            return skip("requires single-block MTP with vocab > 65536");
        }
    }
    if (name == "LLAMA_NANO_FUSE_DRAFT0" && e.value("cap_default", false)) {
        if (caps.n_layer_nextn != 1) {
            return skip("requires single-block MTP");
        }
    }
    if (name == "GGML_CUDA_COMPACT_NUCLEUS" && e.value("cap_default", false)) {
        if (!caps.all_cuda || env_explicitly_zero("LLAMA_NANO_COMPACT_NUCLEUS")) {
            return skip("requires CUDA and LLAMA_NANO_COMPACT_NUCLEUS != 0");
        }
    }
    if (name == "LLAMA_NANO_GPU_MASK" && env_explicitly_zero("GGML_CUDA_GPU_MASK")) {
        return skip("GGML_CUDA_GPU_MASK=0 kill switch");
    }
    (void) params;
    return false;
}

// LLAMA_BASE_ALONE=1 (measurement only, default off): with LLAMA_ARCH_DEFAULTS=0 the base still applies and ignores every row,
// so "tables off" and "tables off + base" differ by the base alone. Does nothing while the tables are on.
static bool base_alone() {
    return !common_arch_defaults_enabled() && env_explicitly_on("LLAMA_BASE_ALONE");
}

bool common_arch_base_enabled(const std::string & arch) {
    // legacy keeps the base off, LLAMA_ARCH_DEFAULTS=1 included
    return env_explicitly_on("LLAMA_BASE_FAST") && !ggml_defaults_legacy() && (common_arch_defaults_enabled() || base_alone()) &&
            !arch.empty();
}

// what the row says about a base entry ("" = nothing): a veto, a value of its own, or its own condition that keeps it off
static std::string row_blocks_base(const json & row, const std::string & name, const common_params & params,
        const common_runtime_caps & caps) {
    for (const auto & v : row.value("veto", std::vector<std::string>())) {
        if (v == name) {
            return "vetoed by the row";
        }
    }
    for (const auto & e : row["apply_env"]) {
        if (e["env"].get<std::string>() == name) {
            std::string why;
            const uint32_t n_ctx = params.n_ctx > 0 ? (uint32_t) params.n_ctx : 0u;
            return apply_env_entry_skipped(e, params, caps, n_ctx, &why) ? "row condition: " + why : "the row sets it";
        }
    }
    if (row.contains("spec") && row["spec"].is_object() && row["spec"].contains("env")) {
        for (const auto & e : row["spec"]["env"]) {
            if (e["env"].get<std::string>() == name) {
                return "set with the row's drafter only";
            }
        }
    }
    return "";
}

static std::vector<common_arch_base_entry> base_decide(const std::string & arch, const common_params & params,
        const common_runtime_caps & caps) {
    std::vector<common_arch_base_entry> res;
    if (!common_arch_base_enabled(arch) || !caps.all_ampere || !arch_table().contains("base")) {
        return res;
    }
    const json * row = base_alone() ? nullptr : arch_row(arch);
    const uint32_t n_ctx = params.n_ctx > 0 ? (uint32_t) params.n_ctx : 0u;
    for (const auto & e : arch_table()["base"]) {
        common_arch_base_entry d;
        d.env   = e["env"].get<std::string>();
        d.value = apply_env_value(e, params);
        d.builtin_head = e.value("builtin_head", false);
        if (row) {
            d.blocked = row_blocks_base(*row, d.env, params, caps);
        }
        // the by-name Qwen4 table's own switches: an architecture with a row keeps the settings it was measured with
        if (d.blocked.empty() && row && e.value("unrowed_only", false)) {
            d.blocked = "the architecture has a row of its own";
        }
        std::string why;
        if (d.blocked.empty() && apply_env_entry_skipped(e, params, caps, n_ctx, &why)) {
            d.blocked = why;
        }
        // "with": only together with that entry, which stands before it
        d.with = e.value("with", std::string());
        if (d.blocked.empty() && !d.with.empty() && std::none_of(res.begin(), res.end(),
                    [&](const common_arch_base_entry & o) { return o.env == d.with && o.blocked.empty(); })) {
            d.blocked = "comes only with " + d.with + " from the base";
        }
        res.push_back(d);
    }
    return res;
}

std::vector<common_arch_base_entry> common_arch_base_decide(const common_params & params, bool all_ampere, bool all_sm86) {
    common_runtime_caps caps = probe_runtime_caps(params);
    caps.all_cuda = caps.all_sm80_plus = caps.all_ampere = all_ampere;
    caps.all_sm86 = all_ampere && all_sm86;
    return base_decide(caps.arch, params, caps);
}

static void apply_capability_defaults(const common_params & params, const common_runtime_caps & caps) {
    if (ggml_defaults_legacy()) {
        return;
    }
    // the name checks below are by-name data: LLAMA_ARCH_BYNAME=0 leaves only the capability conditions
    const std::string arch = llama_arch_byname() ? caps.arch : std::string();
    auto set_if_unset = [&](const char * name, const char * val) {
        if (!getenv(name)) {
            common_set_env(name, val);
            env_by_table().insert(name);
        }
    };
    // Allow-list models whose Ampere/GPU-mask/HC-fuse/hist-topk capability defaults have been gated
    // (nemochonk) so already-shipped models (including un-rowed deepseek41 and other DSA models) stay untouched
    // until each passes its own ABBA + KLD gate.
    const bool cap_arch_ok = (arch == "nemochonk");

    // Hardware-gated sm_86 Ampere bit-exact kernel defaults
    if (cap_arch_ok && caps.all_sm86) {
        set_if_unset("GGML_CUDA_AMP_EVICT_FIRST", "1");
        set_if_unset("GGML_CUDA_AMP_L2_SWIZZLE",  "1");
        set_if_unset("GGML_CUDA_AMP_QPTX",        "1");
    }
    // Hardware-gated sm_80+ GPU causal/SWA mask for all models (respects GGML_CUDA_GPU_MASK=0 / LLAMA_NANO_GPU_MASK=0)
    if (caps.all_sm80_plus && !getenv("GGML_CUDA_GPU_MASK")) {
        set_if_unset("LLAMA_NANO_GPU_MASK", "1");
    }
    // Model-capability-gated sm_80+ 3-stream hyper-connection fusion
    if (cap_arch_ok && caps.all_sm80_plus && caps.hc_streams == 3) {
        set_if_unset("GGML_CUDA_NANO_HC_FUSE", "1");
    }
    // Model-capability-gated sm_80+ DSA histogram Top-K (excludes QSA clock-pool models with compress_ratios)
    if (cap_arch_ok && caps.all_sm80_plus && caps.indexer_top_k > 64 && !caps.has_compress_ratios) {
        set_if_unset("GGML_CUDA_TOPK_HIST_DIRECT", "1");
    }
    // Model-capability-gated sm_80+ Householder-3 GDP tapefold (layer-split, single-slot only)
    if (caps.all_sm80_plus && caps.has_gdp_r3 && !caps.is_tensor_split && caps.single_slot) {
        set_if_unset("LLAMA_M5_GDP_TAPEFOLD", "1");
    }
    // Keep hybrid 4-gram relay strictly in-place (<= rs_cap) on NemoChonk (avoids 286-544 ms wide w15/w23/w31 spikes)
    if (arch == "nemochonk") {
        set_if_unset("LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE", "0");
        set_if_unset("LLAMA_MOE_CACHE_PRIOR_BONUS", "0.04");
    }
    // T=8 verify window + MTP-to-suffix-lookup tail chaining + cost-aware depth policy (single-slot nemochonk)
    if (arch == "nemochonk" && caps.single_slot) {
        set_if_unset("LLAMA_SPEC_MTP_LOOKUP_CHAIN", "1");
    }
    // Native ONEGRAPH CPU-split for Mistral 5 Nano (scoped strictly to np=1, single-card, layer-split)
    if (arch == "nemochonk" && caps.single_slot && caps.single_card && !caps.is_tensor_split) {
        set_if_unset("GGML_MOE_CPU_SPLIT", "1");
    }
    // Frequency-ranked Tekken 262K BPE draft shortlist (nemochonk single-block MTP)
    if (arch == "nemochonk" && caps.n_layer_nextn == 1 && (caps.n_vocab == 0 || caps.n_vocab > 65536) &&
            !env_explicitly_zero("LLAMA_NANO_SHORTLIST_FORCE")) {
        set_if_unset("LLAMA_NANO_DRAFT_SHORTLIST", "65536");
    }
    // Fused catch-up + draft-0 single-launch MTP & GPU compact nucleus sampler
    if (arch == "nemochonk" && caps.n_layer_nextn == 1) {
        set_if_unset("LLAMA_NANO_FUSE_DRAFT0", "1");
    }
    if (arch == "nemochonk" && caps.all_cuda && !env_explicitly_zero("LLAMA_NANO_COMPACT_NUCLEUS")) {
        set_if_unset("GGML_CUDA_COMPACT_NUCLEUS", "1");
    }
    // Nano decode kernel set (one sm_80+ card, single or multi-slot): dedicated FP matvecs, small-op fusions,
    // and cooperative SMEM sparse-attention kernels. Coarse n_kv pad (LLAMA_NANO_KVPAD_AUTO) stays single-slot
    // only. Each variable =0 turns one off; LLAMA_DEFAULTS=legacy turns all off.
    if (arch == "nemochonk" && caps.single_card && !caps.is_tensor_split && caps.all_cuda &&
            caps.all_sm80_plus) {
        for (const char * e : { "GGML_CUDA_NANO_FPMV", "GGML_CUDA_NANO_BUCKET_REMAP", "GGML_CUDA_NANO_HC_FUSE_EXT",
                "GGML_CUDA_NANO_RELU_SQR_PREP", "GGML_CUDA_NANO_SMQA_MERGE", "GGML_CUDA_NANO_SMQA_SORT",
                "GGML_CUDA_NANO_TOPK_SORT", "GGML_CUDA_NANO_SMQA_ATTN", "GGML_CUDA_NANO_SMQA_COOP",
                "GGML_CUDA_NANO_QSA_IMMA" }) {
            set_if_unset(e, "1");
        }
        if (caps.single_slot) {
            set_if_unset("LLAMA_NANO_KVPAD_AUTO", "1");
        }
    }
    // LLAMA_NANO_KVPAD_AUTO=1 (default on for one slot and one card): coarse decode n_kv pad on one-slot nemochonk. The base 256-cell pad changes the
    // verify and draft graphs every 256 positions (a rebuild plus CUDA graph recapture of 28-60 ms, about 1.0 ms/round
    // at 96K); the existing NEONKERN step (LLAMA_NK_KV_PAD) makes that once per 4,096. LLAMA_NK_KV_PAD_MIN stays at its
    // default (4,096 used cells): below that n_kv stays on the 256 pad, so a prompt of up to 2,048 tokens keeps the dense attention path.
    if (arch == "nemochonk" && caps.single_slot && env_explicitly_on("LLAMA_NANO_KVPAD_AUTO")) {
        set_if_unset("LLAMA_NK_KV_PAD", "4096");
    }
    // Paired-only GPU draft-ahead + exact p/q + GPU verify (nemochonk, 24 GB 1-card 1-slot <=160K ctx).
    // When params.n_ctx == 0 (auto-fit), also publish LLAMA_MTP_AUTO_CTX_MAX=163840 so both llama-context
    // (mtp_draft_ahead_init) and server-context disable ALL THREE together if --fit expands past 160K.
    if (arch == "nemochonk" && caps.n_layer_nextn == 1 && caps.single_slot && caps.single_card &&
            caps.card_24g && !caps.is_tensor_split && caps.all_cuda &&
            (params.n_ctx <= 0 || params.n_ctx <= 163840 || env_explicitly_on("LLAMA_NANO_DA_ANYCTX")) &&
            !mtp_draft_ahead_pair_killed()) {
        const bool auto_da = !getenv("LLAMA_MTP_DRAFT_AHEAD");
        set_if_unset("LLAMA_MTP_DRAFT_AHEAD",    "1");
        set_if_unset("LLAMA_MTP_AHEAD_EXACT_PQ", "1");
        set_if_unset("LLAMA_MTP_GPU_VERIFY",     "1");
        if (auto_da) {
            // LLAMA_NANO_DA_ANYCTX=1 (default off): no reserved-context bound; "0" means no bound in llama-context and keeps
            // its below-24 GB check, which only runs while this variable is set
            set_if_unset("LLAMA_MTP_AUTO_CTX_MAX", env_explicitly_on("LLAMA_NANO_DA_ANYCTX") ? "0" : "163840");
        }
    }
}

static void apply_row_defaults(const json & row, const common_params & params, const common_runtime_caps & caps,
        const std::string & arch) {
    const std::string lean = row["lean_prompt"].value(card_class(params), "auto");
    if ((lean == "on" || lean == "off") && !getenv("LLAMA_LEAN_PROMPT")) {
        common_set_env("LLAMA_LEAN_PROMPT", lean == "on" ? "1" : "0");
        env_by_table().insert("LLAMA_LEAN_PROMPT");
    }
    const uint32_t effective_ctx = params.n_ctx > 0 ? (uint32_t) params.n_ctx : 0u;
    for (const auto & e : row["apply_env"]) {
        if (apply_env_entry_skipped(e, params, caps, effective_ctx)) {
            continue;
        }
        const std::string name = e["env"].get<std::string>();
        if (!env_is_set(name)) {
            common_set_env(name, apply_env_value(e, params));
            env_by_table().insert(name);
        }
    }
    const bool drafter_values = common_arch_memory_of_model(params.model.path) == arch;
    if (const json * senv = drafter_values ? spec_env_for_run(&row, params) : nullptr) {
        for (const auto & e : *senv) {
            if (e.value("single_slot", false) && params.n_parallel > 1) {
                continue; // measured at one slot only
            }
            const std::string name = e["env"].get<std::string>();
            if (!env_is_set(name)) {
                common_set_env(name, e["value"].get<std::string>());
                env_by_table().insert(name);
            }
        }
    }
}

static void apply_base_defaults(const common_params & params, const common_runtime_caps & caps, const std::string & arch) {
    int n_base = 0;
    std::set<std::string> mine; // set here: a companion follows only the base's own value
    for (const auto & d : base_decide(arch, params, caps)) {
        if (d.blocked.empty() && !env_is_set(d.env) && (d.with.empty() || mine.count(d.with))) {
            mine.insert(d.env);
            common_set_env(d.env.c_str(), d.value);
            env_by_table().insert(d.env);
            n_base++;
        }
    }
    if (n_base > 0) {
        LOG_INF("arch-defaults: LLAMA_BASE_FAST: %d base switches set for '%s'\n", n_base, arch.c_str());
    }
}

void common_arch_base_apply(const common_params & params, bool all_ampere, bool all_sm86) {
    common_runtime_caps caps = probe_runtime_caps(params);
    caps.all_cuda = caps.all_sm80_plus = caps.all_ampere = all_ampere;
    caps.all_sm86 = all_ampere && all_sm86;
    apply_base_defaults(params, caps, caps.arch);
    common_q4s_pipestop::refresh();
}

void common_arch_base_drafter_apply(const common_params & params, common_speculative_type type) {
    common_params p = params;
    p.speculative.types.push_back(type); // the drafter about to be chosen
    const common_runtime_caps caps = probe_runtime_caps(p);
    std::set<std::string> mine;
    for (const auto & d : base_decide(caps.arch, p, caps)) {
        if (d.builtin_head && d.blocked.empty() && !env_is_set(d.env) && (d.with.empty() || mine.count(d.with))) {
            mine.insert(d.env);
            common_set_env(d.env.c_str(), d.value);
            env_by_table().insert(d.env);
            env_drafter_early().insert(d.env);
        }
    }
    if (!mine.empty()) {
        LOG_INF("arch-defaults: LLAMA_BASE_FAST: %zu drafter switches set for '%s'\n", mine.size(), caps.arch.c_str());
        common_q4s_pipestop::refresh();
    }
}

void common_arch_base_drafter_revert() {
    if (env_drafter_early().empty()) {
        return;
    }
    for (const auto & name : env_drafter_early()) {
#ifdef _WIN32
        _putenv_s(name.c_str(), "");
#else
        unsetenv(name.c_str());
#endif
        env_by_table().erase(name);
    }
    env_drafter_early().clear();
    common_q4s_pipestop::refresh();
}

void common_arch_base_drafter_stop_off() {
    // "0" stays recorded as a table value: the apply at load finds it set, and it is not taken for the user's choice
    common_set_env("LLAMA_Q4S_PIPESTOP", "0");
    env_by_table().insert("LLAMA_Q4S_PIPESTOP");
    env_drafter_early().insert("LLAMA_Q4S_PIPESTOP");
    common_q4s_pipestop::refresh();
}

std::vector<std::pair<std::string, std::string>> common_arch_base_drafter_save() {
    std::vector<std::pair<std::string, std::string>> saved;
    for (const auto & name : env_drafter_early()) {
        const char * v = getenv(name.c_str());
        saved.emplace_back(name, v ? v : "");
    }
    return saved;
}

void common_arch_base_drafter_restore(const std::vector<std::pair<std::string, std::string>> & saved) {
    common_arch_base_drafter_revert(); // a switch set after the snapshot, also after an empty one, goes
    if (saved.empty()) {
        return;
    }
    for (const auto & [name, value] : saved) {
        common_set_env(name.c_str(), value);
        env_by_table().insert(name);
        env_drafter_early().insert(name);
    }
    common_q4s_pipestop::refresh();
}

bool common_arch_env_by_table(const char * name) {
    return env_by_table().count(name) != 0 && getenv(name) != nullptr;
}

void common_arch_defaults_apply(const common_params & params) {
    bool & done = arch_defaults_done();
    if (done) {
        return; // the first init is the main model (a draft init must not re-decide)
    }
    done = true;
    const common_runtime_caps caps = probe_runtime_caps(params);
    const std::string arch = !caps.arch.empty() ? caps.arch : common_arch_of_model(params.model.path);
    note_env("LLAMA_LEAN_PROMPT");
    for (const char * cap_env : {
            "GGML_CUDA_AMP_EVICT_FIRST", "GGML_CUDA_AMP_L2_SWIZZLE", "GGML_CUDA_AMP_QPTX",
            "LLAMA_NANO_GPU_MASK", "GGML_CUDA_GPU_MASK", "GGML_CUDA_NANO_HC_FUSE",
            "GGML_CUDA_TOPK_HIST_DIRECT", "LLAMA_M5_GDP_TAPEFOLD", "LLAMA_NANO_DRAFT_SHORTLIST",
            "LLAMA_NANO_SHORTLIST_FORCE", "LLAMA_NANO_FUSE_DRAFT0", "GGML_CUDA_COMPACT_NUCLEUS", "LLAMA_NANO_COMPACT_NUCLEUS",
            "LLAMA_MTP_DRAFT_AHEAD", "LLAMA_MTP_AHEAD_EXACT_PQ", "LLAMA_MTP_GPU_VERIFY",
            "LLAMA_MTP_AUTO_CTX_MAX", "LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE",
            "LLAMA_MOE_CACHE_PRIOR_BONUS", "GGML_MOE_CPU_SPLIT",
            "GGML_CUDA_NANO_FPMV", "GGML_CUDA_NANO_BUCKET_REMAP", "GGML_CUDA_NANO_HC_FUSE_EXT", "GGML_CUDA_NANO_RELU_SQR_PREP",
            "GGML_CUDA_NANO_SMQA_MERGE", "GGML_CUDA_NANO_SMQA_SORT", "GGML_CUDA_NANO_TOPK_SORT", "GGML_CUDA_NANO_SMQA_ATTN",
            "GGML_CUDA_NANO_SMQA_COOP", "LLAMA_SPEC_MTP_LOOKUP_CHAIN",
            "GGML_CUDA_NANO_QSA_IMMA", "LLAMA_NANO_KVPAD_AUTO"}) {
        note_env(cap_env);
    }
    const json * row = arch_row(arch);
    if (env_explicitly_on("LLAMA_BASE_FAST")) {
        for (const auto & e : arch_table()["base"]) {
            note_env(e["env"].get<std::string>());
        }
    }
    if (row) {
        for (const char * list : {"env_on", "apply_env", "watch"}) {
            for (const auto & e : (*row)[list]) {
                note_env(e["env"].get<std::string>());
            }
        }
        if (row->contains("spec") && (*row)["spec"].is_object() && (*row)["spec"].contains("env")) {
            for (const auto & e : (*row)["spec"]["env"]) {
                note_env(e["env"].get<std::string>());
            }
        }
    }
    if (!common_arch_defaults_enabled()) {
        apply_base_defaults(params, caps, arch); // sets nothing without LLAMA_BASE_ALONE=1
        return;
    }
    // Apply universal / model-capability defaults first (covers models with or without an arch row).
    apply_capability_defaults(params, caps);
    // the row first, then the base under it: precedence is user env or flag > card preset > row (value or veto) > base
    if (row) {
        apply_row_defaults(*row, params, caps, arch);
    }
    apply_base_defaults(params, caps, arch);
    common_q4s_pipestop::refresh();
}

void common_arch_defaults_sync_spec(common_params & params) {
    const std::string arch = common_arch_memory_of_model(params.model.path);
    // the confidence stop needs its deeper cap: by name, or because the structural base set the stop for this model's shape
    const bool by_name = common_arch_defaults_enabled() && (arch == "qwen4exp" || arch == "qwen35");
    const bool by_base = common_arch_base_enabled(arch) && common_arch_env_by_table("LLAMA_Q4S_PIPESTOP");
    if (!by_name && !by_base) {
        return;
    }
    const auto & pc = common_q4s_pipestop::cfg();
    if (!pc.on) {
        return;
    }
    auto & spec = params.speculative;
    const bool has_mtp = std::find(spec.types.begin(), spec.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != spec.types.end() ||
                         std::find(spec.types.begin(), spec.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != spec.types.end();
    if (!has_mtp) {
        return;
    }
    const bool user_n_max          = spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX;
    const bool user_n_min_adaptive = spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE;
    if (!user_n_max) {
        int32_t n_max = pc.n_max_default;
        if (user_n_min_adaptive) {
            n_max = std::max(n_max, spec.draft.n_min_adaptive);
        }
        spec.draft.n_max = n_max;
        if (!user_n_min_adaptive) {
            spec.draft.n_min_adaptive = std::min(spec.draft.n_min_adaptive, spec.draft.n_max);
        }
    }
}

bool common_arch_spec_default_get(const std::string & arch, common_arch_spec_default & out) {
    const json * row = arch_row(arch);
    if (!row || !common_arch_defaults_enabled() || !row->contains("spec") || (*row)["spec"].is_null()) {
        return false;
    }
    const json & s = (*row)["spec"];
    out.type        = s.value("type", "");
    out.model       = s.value("model", "");
    out.model_alt   = s.value("model_alt", std::vector<std::string>());
    out.ngl         = s.value("ngl", -1);
    out.ubatch      = s.value("ubatch", 0);
    out.type_k      = s.value("type_k", "");
    out.type_v      = s.value("type_v", "");
    out.min_gpu_mib = s.value("min_gpu_mib", (size_t) 0);
    out.why         = s.value("why", "");
    out.preset      = s.value("preset", "");
    out.kill_env    = s.value("kill_env", "");
    out.opt_in      = s.value("opt_in", false);
    out.sampling    = s.value("sampling", "");
    out.n_max       = s.value("n_max", -1);
    out.n_min       = s.value("n_min", -1);
    out.p_min       = s.value("p_min", -1.0f);
    out.mb_mtp      = s.contains("mb_mtp") ? (s["mb_mtp"].get<bool>() ? 1 : 0) : -1;
    out.fit         = s.value("fit", "");
    out.single_slot = s.value("single_slot", false);
    out.single_slot_tsplit = s.value("single_slot_tsplit", false);
    out.same_shape  = s.value("same_shape", false);
    out.plain_only  = s.value("plain_only", false);
    return !out.type.empty() && !out.model.empty();
}

bool common_arch_spec_default_killed(const common_arch_spec_default & row) {
    const char * v = row.kill_env.empty() ? nullptr : getenv(row.kill_env.c_str());
    if (row.opt_in) {
        return !(v && strcmp(v, "1") == 0); // opt-in row: only <kill_env>=1 runs it
    }
    return v && strcmp(v, "0") == 0;
}

bool common_arch_spec_default_needs_one_slot(const common_arch_spec_default & row, const common_params & params) {
    return params.n_parallel > 1 && (row.single_slot || (row.single_slot_tsplit && params.split_mode == LLAMA_SPLIT_MODE_TENSOR));
}

// the spec row that is the table's pick for this run: a preset row counts only under its preset, at one slot, with its
// kill switch unset (an opt-in row: set to 1) and its file beside the model (else the arch's spec_note drafter is the pick)
static const json * spec_row_for_run(const json * row, const common_params & params) {
    if (!row || !row->contains("spec") || (*row)["spec"].is_null()) {
        return nullptr;
    }
    const json & s = (*row)["spec"];
    const std::string preset = s.value("preset", "");
    if (!preset.empty()) {
        common_arch_spec_default d;
        d.model     = s.value("model", "");
        d.model_alt = s.value("model_alt", std::vector<std::string>());
        d.kill_env  = s.value("kill_env", "");
        d.opt_in    = s.value("opt_in", false);
        if (!common_arch_defaults_enabled() || preset != params.card_preset || params.n_parallel != 1 || common_arch_spec_default_killed(d) ||
                common_arch_spec_default_file(d, params.model.path).empty()) {
            return nullptr;
        }
    } else {
        // arch row: its kill switch and single-slot rule decide whether its drafter runs (NANBEIGE AUTODRAFT review)
        common_arch_spec_default d;
        d.kill_env = s.value("kill_env", "");
        d.opt_in   = s.value("opt_in", false);
        d.single_slot        = s.value("single_slot", false);
        d.single_slot_tsplit = s.value("single_slot_tsplit", false);
        if (common_arch_spec_default_killed(d) || common_arch_spec_default_needs_one_slot(d, params)) {
            return nullptr;
        }
    }
    return &s;
}

std::string common_arch_spec_default_file(const common_arch_spec_default & row, const std::string & model_path) {
    if (model_path.empty()) {
        return "";
    }
    const auto dir = std::filesystem::path(model_path).parent_path();
    std::vector<std::string> names = { row.model };
    names.insert(names.end(), row.model_alt.begin(), row.model_alt.end());
    std::error_code ec;
    for (const auto & name : names) {
        const std::string file = (dir / name).string();
        if (!name.empty() && std::filesystem::is_regular_file(file, ec)) {
            return file;
        }
    }
    return "";
}

// -------------------------------------------------------------------------------------------------------------------
// report

static std::string kv_name(ggml_type t, uint32_t sj_bits) {
    if (sj_bits > 0) {
        return "sjkvarn" + std::to_string(sj_bits);
    }
    return t == GGML_TYPE_COUNT ? "unset" : ggml_type_name(t);
}

void common_arch_defaults_report(const common_params & params, const llama_model * model, const llama_context * ctx) {
    static bool done = false;
    const char * off = getenv("LLAMA_ENGAGED_REPORT");
    if (done || (off && off[0] == '0') || !model || !ctx) {
        return;
    }
    done = true;
    char buf[128] = {0};
    std::string arch = llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) > 0 ? buf : "";
    const json * row = arch_row(arch);
    const std::string cls = card_class(params);
    const bool table_on = common_arch_defaults_enabled();
    std::vector<std::string> lines;
    std::vector<std::string> differ;
    // state: ON / OFF / OVERRIDE / N/A / MISMATCH (a table name set at runtime by code other than the table)
    auto add = [&](const char * state, const std::string & lever, const std::string & value, const std::string & why) {
        lines.push_back(string_format("  [%-8s] %-26s %-28s %s", state, lever.c_str(), value.c_str(), why.c_str()));
    };
    auto src_env = [&](const std::string & name) -> std::string {
        if (env_by_table().count(name)) return "table";
        if (env_preset().count(name)) return "set before boot";
        return getenv(name.c_str()) ? "engine" : "default";
    };

    // ub ladder (UBDEFAULT)
    {
        const char * ub = getenv("LLAMA_UBDEFAULT");
        const char * ladder = getenv("LLAMA_DEEPCTX_LADDER");
        const bool ubdef = !(ub && ub[0] == '0');
        const bool on = ubdef ? (!ladder || !ladder[0] || strcmp(ladder, "0") != 0) : (ladder && strcmp(ladder, "1") == 0);
        add(on ? "ON" : "OFF", "ub ladder", on ? "dynamic" : "fixed",
            !ubdef ? "LLAMA_UBDEFAULT=0 (pre-UBDEFAULT rule)" : (on ? "UBDEFAULT default (LLAMA_DEEPCTX_LADDER=0 off)" : "LLAMA_DEEPCTX_LADDER=0"));
        if (!on) differ.push_back("ub ladder");
    }
    // ub ceiling + batch
    {
        bool needs_ctx = false;
        const int32_t best = common_arch_ub_ceiling_24g(arch, &needs_ctx);
        const int32_t best_b = common_arch_batch_24g(arch);
        const uint32_t ub = llama_n_ubatch(ctx), nb = llama_n_batch(ctx);
        const std::string v = string_format("-ub %u -b %u", ub, nb);
        const llama_model * rm = llama_get_model(ctx);
        bool ub_class_ok = (cls == "24g");
        if (!ub_class_ok && llama_env_01("LLAMA_MGPU_UB_AUTO", false) && rm != nullptr && llama_model_n_expert(rm) == 0 &&
                params.split_mode == LLAMA_SPLIT_MODE_LAYER && params.card_preset.empty()) {
            const size_t n_dev = common_arch_target_gpu_count(params);
            const size_t min_mib = common_arch_min_gpu_total_mib(params);
            size_t sum_mib = 0;
            std::vector<ggml_backend_dev_t> gpus;
            auto push_u = [&](ggml_backend_dev_t dev) {
                if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { return; }
                if (std::find(gpus.begin(), gpus.end(), dev) == gpus.end()) { gpus.push_back(dev); }
            };
            if (!params.devices.empty()) {
                for (auto * d : params.devices) { if (!d) break; push_u(d); }
            } else {
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) { push_u(ggml_backend_dev_get(i)); }
            }
            for (auto * d : gpus) {
                size_t f = 0, t = 0;
                ggml_backend_dev_memory(d, &f, &t);
                sum_mib += t >> 20;
            }
            ub_class_ok = common_ub_auto_vram_qualifies(min_mib, sum_mib, (int) n_dev, params.split_mode, true);
        }
        if (!ub_class_ok) {
            add("N/A", "ub ceiling (24 GB)", v, "card below 23,552 MiB: preset/-ub value");
        } else {
            // NANODEF: the recommendation comes from model identity + placement + policy eligibility, not from the observed ub
            const char * nub_env = getenv("LLAMA_NANO_UB_DEFAULT");
            const bool nano_rec = ggml_defaults_legacy() && llama_model_is_nano(rm) && llama_model_host_expert_bytes(rm) > 0 && !(nub_env && nub_env[0] && atoi(nub_env) == 0);
            const int32_t best_eff = nano_rec ? 1024 : best;
            const bool same = (int32_t) ub == best_eff && (best_b == 0 || (int32_t) nb == best_b);
            const std::string why = string_format("best -ub %d%s%s (%s)", best_eff, best_b ? string_format(" -b %d", best_b).c_str() : "",
                    needs_ctx ? ", needs -c" : "", !params.n_ubatch_auto ? "-ub/-b or preset given" :
                    params.n_ubatch_cap_src.empty() ? "auto" : ("cap from " + params.n_ubatch_cap_src).c_str());
            add(same ? "ON" : (params.n_ubatch_auto && params.n_ubatch_cap_src.empty() ? "OFF" : "OVERRIDE"),
                "ub ceiling (24 GB)", v, why);
            if (!same) differ.push_back("ub ceiling");
        }
    }
    // trunk KV
    {
        const std::string v = kv_name(params.cache_type_k, params.sj_kvarn_bits_k) + "/" + kv_name(params.cache_type_v, params.sj_kvarn_bits_v);
        if (row) {
            const std::string best = (*row)["kv"].value("type_k", "") + "/" + (*row)["kv"].value("type_v", "");
            const bool same = v == best;
            add(same ? "ON" : "OVERRIDE", "KV cache", v, same ? (*row)["kv"].value("why", "") : "best " + best);
            if (!same) differ.push_back("KV");
        } else {
            add("N/A", "KV cache", v, "no table row");
        }
    }
    // flash attention
    add(params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED ? "OFF" : "ON", "flash attention",
        llama_flash_attn_type_name(params.flash_attn_type), "FA routes need -fa on/auto");
    // drafter
    {
        std::string types;
        for (auto t : params.speculative.types) {
            if (t == COMMON_SPECULATIVE_TYPE_NONE) continue;
            types += (types.empty() ? "" : ",") + common_speculative_type_to_str(t);
        }
        const std::string dft = params.speculative.has_dft() ? std::filesystem::path(params.speculative.draft.mparams.path).filename().string() : "";
        const std::string v = types.empty() ? "none" : types + (dft.empty() ? "" : " " + dft);
        std::string best_type;
        const json * srow = spec_row_for_run(row, params);
        if (srow) {
            const size_t min_mib = srow->value("min_gpu_mib", (size_t) 0);
            best_type = common_arch_min_gpu_total_mib(params) >= min_mib ? srow->value("type", "") :
                        srow->value("preset", "").empty() ? "none" : "";
        }
        if (best_type.empty()) {
            const std::string why = params.speculative.auto_qwen4_dflash2
                ? "auto-enabled DFlash 2 companion beside model (LLAMA_QWEN4_DFLASH2=0 or --spec-type none disables)"
                : (row ? row->value("spec_note", "no drafter row") : "no table row");
            add(types.empty() ? "OFF" : "ON", "drafter", v, why);
        } else {
            const bool same = best_type == "none" ? types.empty() : types.find(best_type) != std::string::npos;
            add(same ? (types.empty() ? "OFF" : "ON") : "OVERRIDE", "drafter", v, same ? srow->value("why", "") : "best " + best_type);
            if (!same) differ.push_back("drafter");
        }
        if (!types.empty()) {
            const auto & d = params.speculative.draft;
            // an unset draft type of a file drafter (not MTP) inherits the trunk's plain type (F16 under -ctk sjkvarnN)
            bool mtp = false;
            for (auto t : params.speculative.types) {
                mtp = mtp || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
            }
            auto dname = [&](ggml_type t, ggml_type trunk, int sj_bits) -> std::string {
                if (t != GGML_TYPE_COUNT) return ggml_type_name(t);
                if (sj_bits > 0) return "resolver";
                return params.speculative.has_dft() && !mtp ? ggml_type_name(trunk) : "resolver";
            };
            const std::string dk = dname(d.cache_type_k, params.cache_type_k, params.sj_kvarn_bits_k) + "/" + dname(d.cache_type_v, params.cache_type_v, params.sj_kvarn_bits_v);
            std::string best_dk;
            if (srow && !best_type.empty() && !srow->value("type_k", "").empty()) {
                best_dk = srow->value("type_k", "") + "/" + srow->value("type_v", "");
            }
            if (best_dk.empty()) {
                add("ON", "draft KV", dk, "resolver: quantized draft KV over SJ-KVaRN trunk or MTP, else trunk type");
            } else {
                const bool same = dk == best_dk;
                add(same ? "ON" : "OVERRIDE", "draft KV", dk, same ? "explicit table value" : "best " + best_dk);
                if (!same) differ.push_back("draft KV");
            }
        }
    }
    // lean prompt (LEANAUTO)
    {
        const char * e = getenv("LLAMA_LEAN_PROMPT");
        const bool on = e && atoi(e) != 0;
        const std::string best = row ? (*row)["lean_prompt"].value(cls, "auto") : "auto";
        const std::string src = src_env("LLAMA_LEAN_PROMPT");
        std::string why = src == "engine" ? "free-MiB rule (< 14,336 MiB free after weights, MoE)" : src;
        why += ", best " + best + " on " + cls;
        const bool same = best == "auto" || (best == "on") == on;
        add(same ? (on ? "ON" : "OFF") : "OVERRIDE", "lean prompt", on ? "1" : "0", why);
        if (!same) differ.push_back("lean prompt");
    }
    // parallel
    if (row && (*row).value("parallel", 0) > 0) {
        const int best = (*row).value("parallel", 0);
        const bool same = params.n_parallel == best;
        add(same ? "ON" : "OVERRIDE", "parallel", std::to_string(params.n_parallel), string_format("best -np %d (one user)", best));
        if (!same) differ.push_back("parallel");
    }
    // engine switches and gated flags
    if (row) {
        // fork DEFSYNC: a value that some code other than this table set at runtime ("engine") is a second, hidden
        // source of defaults (the 11-19 trap, and the 0.7.5 llama_model_load stopgap): the row's status disagrees with
        // the runtime default, so it prints MISMATCH and counts as a differing lever
        auto mismatch = [&](const std::string & name, const char * listed) {
            add("MISMATCH", name, getenv(name.c_str()), string_format("listed as %s here, but set at runtime by other code (a hidden "
                "default): move the value into this row's apply_env and drop the other setter", listed));
            differ.push_back("status " + name);
        };
        for (const auto & e : (*row)["env_on"]) {
            const std::string name = e["env"].get<std::string>();
            const char * v = getenv(name.c_str());
            const bool has_v = v != nullptr && v[0] != '\0';
            if (has_v && src_env(name) == "engine") { mismatch(name, "default-ON in code"); continue; }
            const bool killed = has_v && e.value("off", "0") == v;
            const bool legacy_off = !has_v && e.value("legacy_off", false) && ggml_defaults_legacy();
            if (legacy_off) {
                add("OFF", name, "unset", "LLAMA_DEFAULTS=legacy; " + e.value("why", ""));
                differ.push_back(name);
            } else {
                add(killed ? "OFF" : "ON", name, has_v ? v : "unset", (killed ? "kill switch set (" + src_env(name) + "); " : "") + e.value("why", ""));
                if (killed) differ.push_back(name);
            }
        }
        const common_runtime_caps caps = probe_runtime_caps(params);
        const uint32_t effective_ctx = llama_n_ctx(ctx);
        for (const auto & e : (*row)["apply_env"]) {
            const std::string name = e["env"].get<std::string>();
            const char * v = getenv(name.c_str());
            std::string skip_why;
            if (apply_env_entry_skipped(e, params, caps, effective_ctx, &skip_why)) {
                add("N/A", name, v ? v : "unset", skip_why + "; " + e.value("why", ""));
                continue;
            }
            if (v && src_env(name) == "engine") { mismatch(name, "a table value"); continue; }
            std::string expected = apply_env_value(e, params);
            std::string why      = e.value("why", "");
            std::string disp     = v ? v : "unset";
            std::string src      = src_env(name);
            if (params.speculative.draft.dflash2_tune && !common_arch_defaults_env_is_user(name.c_str())) {
                if (name == "LLAMA_SPEC_COPY_FIRST_MIN")   { disp = "16"; expected = "16"; src = "table"; why += " (DFlash 2 auto-default)"; }
                if (name == "LLAMA_SPEC_COPY_FIRST_START") { disp = "4";  expected = "4";  src = "table"; why += " (DFlash 2 auto-default)"; }
            }
            const bool same = (!disp.empty() && disp != "unset") && expected == disp;
            add(same ? "ON" : "OVERRIDE", name, disp,
                src + "; " + (same ? "" : "best " + expected + "; ") + why);
            if (!same) differ.push_back(name);
        }
        bool stack_killed = false;
        if (const json * senv = table_on ? spec_env_for_run(row, params, &stack_killed) : nullptr) {
            for (const auto & e : *senv) {
                if (e.value("single_slot", false) && params.n_parallel > 1) {
                    continue;
                }
                const std::string name = e["env"].get<std::string>();
                const char * v = getenv(name.c_str());
                if (stack_killed && !(v && e.value("value", "") == v)) {
                    add("OFF", name, v ? v : "unset", "kill switch " + (*row)["spec"].value("env_kill", "") + "=0; " + e.value("why", ""));
                    differ.push_back(name);
                    continue;
                }
                if (v && src_env(name) == "engine") { mismatch(name, "a drafter value"); continue; }
                const bool same = v && e.value("value", "") == v;
                add(same ? "ON" : "OVERRIDE", name, v ? v : "unset",
                    src_env(name) + "; " + (same ? "" : "best " + e.value("value", "") + "; ") + e.value("why", ""));
                if (!same) differ.push_back(name);
            }
        }
        for (const auto & e : (*row)["watch"]) {
            const std::string name = e["env"].get<std::string>();
            const char * v = getenv(name.c_str());
            const bool on = v && v[0] && strcmp(v, "0") != 0;
            if (v && src_env(name) == "engine") { mismatch(name, "gated, default off"); continue; }
            add(on ? "ON" : "OFF", name, v ? v : "unset", std::string(on ? src_env(name) + "; " : "gated, default off; ") + e.value("why", ""));
        }
    }

    LOG_WRN("engaged path (DEFPATH table %s, arch %s, card %s, %s; LLAMA_ENGAGED_REPORT=0 hides this):\n",
            arch_table().value("version", "?").c_str(), arch.empty() ? "?" : arch.c_str(), cls.c_str(),
            !row ? "NO ROW" : (table_on ? "table on" : "table off: LLAMA_ARCH_DEFAULTS=0"));
    for (const auto & l : lines) {
        LOG_WRN("%s\n", l.c_str());
    }
    if (!row) {
        LOG_WRN("  no arch-defaults row for '%s': every lever is at the engine default, none is checked against a best "
                "config; add a row to common/arch-defaults.cpp after its first speed gate\n", arch.c_str());
    } else if (differ.empty()) {
        LOG_WRN("  all levers match the %s best config (%s)\n", cls.c_str(), row->value("name", "").c_str());
    } else {
        std::string d;
        for (const auto & x : differ) d += (d.empty() ? "" : ", ") + x;
        LOG_WRN("  %zu lever(s) differ from the %s best config: %s\n", differ.size(), cls.c_str(), d.c_str());
    }
}
