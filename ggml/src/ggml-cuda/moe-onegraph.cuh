#pragma once

#include "common.cuh"

// fork (ONEGRAPH, backlog #101): GGML_OP_MOE_OG_SLOTS, the GPU-anchored MoE cache lookup (protocol: ggml-moe-onegraph.h).
// Kernel 1 (one block) publishes the ids to the host ring and, on a miss, waits for the host worker's answer;
// kernel 2 does the answer's copies, applies its slot map changes and writes the slots.
void ggml_cuda_moe_og_slots(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_moe_og_supported(const ggml_tensor * op);
int ggml_cuda_moe_og_join(ggml_cgraph * graph, int i);

// Page-lock a host range read-only and mapped for the copies of kernel 2.
// Returns a release token that unpins exactly this registration, or
// null on failure; *dev receives the device alias of ptr (which may differ from ptr on WDDM).
void * ggml_backend_cuda_moe_og_pin_alias(ggml_backend_t backend, void * ptr, size_t size, void ** dev);
void ggml_backend_cuda_moe_og_unpin_token(void * token);

// Device address of an already mapped host allocation of known size (legacy ONEGRAPH modes 0..1).
void * ggml_backend_cuda_moe_og_host_alias(ggml_backend_t backend, void * ptr, size_t size);

// Blocker #8: versioned v2 ring registration entry point required by exact-PF modes 2..6.
// Validates (proto_ver, rec_size, ring_size, ext_size, ctrl_bytes_exact) and registers ring_dev -> host ring
// so the backend rejects unregistered rings, wrong protocol tags, and incompatible ctrl sizes BEFORE launch.
void * ggml_backend_cuda_moe_og_host_alias_v2(ggml_backend_t backend, void * ptr, size_t size,
        uint32_t proto_ver, size_t rec_size, size_t ring_size, size_t ext_size, size_t ctrl_bytes_exact);
void ggml_backend_cuda_moe_og_v2_unbind(void * ring_dev);

// Bind/unbind the host prefetch ring pointer for a ring device address so op_mode == 1 never
// dereferences ring_dev on the host (required on WDDM when ring_dev != ring).
void ggml_backend_cuda_moe_og_pf_bind(void * ring_dev, void * pf_host);

// S5/Blocker #8: report backend-compiled ONEGRAPH protocol version and struct sizes (legacy & v2).
void ggml_backend_cuda_moe_og_proto_info(uint32_t * version, size_t * rec_size, size_t * ring_size, size_t * ctrl_bytes);
void ggml_backend_cuda_moe_og_proto_info_v2(uint32_t * version, size_t * rec_size, size_t * ring_size,
        size_t * ext_size, size_t * ctrl_bytes_legacy, size_t * ctrl_bytes_exact);
