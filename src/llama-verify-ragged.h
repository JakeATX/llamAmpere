#pragma once

#include <cstdint>
#include <vector>

// LLAMA_VERIFY_RAGGED=1 (default OFF): multi-user speculative verify in ONE ubatch when the users' draft widths differ.
// A ragged ubatch holds S >= 2 sequences (one KV stream each) with their own row counts, stream-major (all rows of
// seq_id_unq[0], then seq_id_unq[1], ...): llama_ubatch::is_ragged(), rows in data->seq_rows. The KV cache places each
// stream's rows (find_slot / apply_ubatch / k,v idxs) and fills ONE mask [n_kv, n_tokens, 1, 1] whose row t is masked
// against its own stream's cells (the D2 node form of the ragged window-attention kernel, GGML_CUDA_INKATTN_RAG).
// Unset or 0: no ragged ubatch is ever made and every path below is the equal split as before.

constexpr uint32_t LLAMA_VERIFY_RAGGED_ROWS_MAX  = 8;  // rows per stream (window-attention kernel limit)
constexpr uint32_t LLAMA_VERIFY_RAGGED_TOTAL_MAX = 32; // rows per ubatch (row-group bit mask of the node, op_params[12])

// the env switch (read once)
bool llama_verify_ragged_on();

// rows per stream the splitter may take as one ragged ubatch, 0 = off. Non-zero only with LLAMA_VERIFY_RAGGED=1 AND
// GGML_CUDA_INKATTN_RAG=1 (the ragged window-attention node; without it the node would run on the CPU). The memory that
// asks must also have a graph that takes ragged ubatches (llama_memory_hybrid_iswa: Inkling 2, shift rollback layout).
uint32_t llama_verify_ragged_rows_max();

// count one ragged ubatch; logs "[VERIFY-RAGGED] ENGAGED" (WARN: the server log drops INFO) at 1, 64 and every 4096
void llama_verify_ragged_note(const std::vector<uint32_t> & rows);

// FLASH_ATTN_EXT row-group bits of a ragged ubatch (op_params[12]): bit r set iff row r starts a stream (bit 0 always)
uint32_t llama_verify_ragged_row_groups(const std::vector<uint32_t> & rows);

// short-convolution maps of a ragged ubatch (S = rows.size() streams, T_max = the widest, W = n_past + T_max):
//   pad[s*W + j]: source row of column j of stream s in [past (S*n_past rows, stream-major) | ubatch rows (sum rows)];
//                 each stream's [past | rows] is right-aligned in its W columns, the front repeats its first past row
//                 (never read by a kept output or a stored state), so the last n_past columns are its new state
//   out[t]:       column of ubatch row t in the [S*T_max] conv output (stream s at s*T_max + T_max - rows[s] + j)
void llama_verify_ragged_conv_maps(const std::vector<uint32_t> & rows, uint32_t n_past, std::vector<int32_t> & pad,
        std::vector<int32_t> & out);

// rows[s] = rows left of sequence set s (stream order). True when they should go as ONE ragged ubatch: 2+ sets, every
// set 1..rows_max rows, sum <= min(n_ubatch, total_max), and not all equal (an equal round stays on the equal split).
bool llama_verify_ragged_fits(const std::vector<uint32_t> & rows, uint32_t n_ubatch, uint32_t rows_max, uint32_t total_max);
