#pragma once

#include "common.cuh"

// fork (ONEGRAPH, backlog #101): GGML_OP_MOE_OG_SLOTS, the GPU-anchored MoE cache lookup (protocol: ggml-moe-onegraph.h).
// Kernel 1 (one block) publishes the ids to the host ring and, on a miss, waits for the host worker's answer;
// kernel 2 does the answer's copies, applies its slot map changes and writes the slots.
void ggml_cuda_moe_og_slots(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_moe_og_supported(const ggml_tensor * op);

// Page-lock a host range read-only and mapped for the copies of kernel 2.
// Returns a release token that unpins exactly this registration, or
// null on failure; *dev receives the device alias of ptr (which may differ from ptr on WDDM).
void * ggml_backend_cuda_moe_og_pin_alias(ggml_backend_t backend, void * ptr, size_t size, void ** dev);
void ggml_backend_cuda_moe_og_unpin_token(void * token);

// Device address of an already mapped host allocation of known size (the pinned ring).
void * ggml_backend_cuda_moe_og_host_alias(ggml_backend_t backend, void * ptr, size_t size);

// Bind/unbind the host prefetch ring pointer for a ring device address so op_mode == 1 never
// dereferences ring_dev on the host (required on WDDM when ring_dev != ring).
void ggml_backend_cuda_moe_og_pf_bind(void * ring_dev, void * pf_host);

// S5: report backend-compiled ONEGRAPH protocol version and struct sizes to prevent mismatched-DLL silent corruption.
void ggml_backend_cuda_moe_og_proto_info(uint32_t * version, size_t * rec_size, size_t * ring_size, size_t * ctrl_bytes);
