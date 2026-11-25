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

// rows per stream the splitter may take as one ragged ubatch, 0 = off. 0 while the graph side is not built (the graph
// must view the far / near / SWA nodes per stream before a ragged ubatch may reach it); with the env set it says so once.
uint32_t llama_verify_ragged_rows_max();

// rows[s] = rows left of sequence set s (stream order). True when they should go as ONE ragged ubatch: 2+ sets, every
// set 1..rows_max rows, sum <= min(n_ubatch, total_max), and not all equal (an equal round stays on the equal split).
bool llama_verify_ragged_fits(const std::vector<uint32_t> & rows, uint32_t n_ubatch, uint32_t rows_max, uint32_t total_max);
