#pragma once

// [TSPVOCAB] op_params[0] marker for a TOP_K / GET_ROWS node that works shard-locally under the meta backend:
//   TOP_K   (src0 split on axis 0, one segment): every device takes the top ne[0]/n_dev of its own slice and returns
//           slice-local column indices; the result is split on axis 0 with ne[0]/n_dev entries per device.
//   GET_ROWS (src0 split on axis 1, src1 = such a TOP_K result split on axis 0): every device gathers its own rows with
//           the slice-local indices; the result is split on axis 1 like src1.
// Only llm_graph_context::build_sampling sets it (LLAMA_TSPLIT_TOPK_SHARD); the op kernels ignore op_params[0] for these ops.
#define GGML_BACKEND_META_SHARD_LOCAL 0x54535648
