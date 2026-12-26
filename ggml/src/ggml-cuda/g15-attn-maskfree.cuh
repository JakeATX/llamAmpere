#pragma once
// Mask-free attention (LLAMA_KQ_MASKFREE, ggml-fa-kqpos.h): the node's mask input is the position descriptor
// [ggml_pos_mask_params | kv_pos[n_groups][n_kv] | rows[n_rows]] and visibility is tested per (row, cell).
#include "common.cuh"

// The node as the table routes see it: src[3] replaced by a one-bit (packed) or F16 table of K->ne[1] cells by
// Q->ne[1] rows (no data), KQPOS mark cleared. tab must outlive node.
void ggml_cuda_kqpos_table_node(const ggml_tensor * dst, bool packed, ggml_tensor & tab, ggml_tensor & node);

// Fill tab (data set, shape from ggml_cuda_kqpos_table_node) from the device descriptor of dst->src[3].
void ggml_cuda_kqpos_fill_table(cudaStream_t stream, const ggml_tensor * dst, const ggml_tensor & tab);
