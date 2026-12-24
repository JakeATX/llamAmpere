#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define RPC_PROTO_MAJOR_VERSION    11
#define RPC_PROTO_MINOR_VERSION    0
#define RPC_PROTO_PATCH_VERSION    6

#ifdef  __cplusplus
// 111: + LSA_R2_MASS (inserted after LSA_PREFETCH; shifts DEPTH_MIX..MOE_OG_SLOTS).
// 113 (UPSYNC 12-02): upstream sync (- ADD1, DIAG_MASK_INF/ZERO; + SLEEP, SIGMOID_BACK), GGML_MAX_SRC 10 -> 12.
// 114: + GGML_OP_QSA_POOL_UPDATE.
// 115: + GGML_OP_TOP_K_ROWS_PACKED.
// 116-117: + GGML_OP_QWEN4_ATTN_GATE_MUL, GGML_OP_QWEN4_MTP_COMB.
// 118: + GGML_OP_DFLASH2_CONV.
// 120 (M5-GDP): + GGML_OP_GDP_NET, appended last (before COUNT): existing op ids are unchanged, so an older peer that does not use
// the new op still interoperates; a peer that sends it to an older server is rejected by the server's op-count check.
// 121 (M5-RES): + GGML_OP_M5_RES (after GDP_NET, SPARSE_MQA).
// 122 (M5-MOE): + GGML_OP_M5_MOE, last.
// 119 (UPSYNC09): upstream catch-up to a48159cd9: RPC supports_op cache (protocol-visible op layout unchanged).
// 123 (SAMPLER-SPLIT-GUMBEL): + GGML_OP_GUMBEL_SAMPLE, last.
// M5 ops appended before COUNT, in order: GDP_NET, SPARSE_MQA, M5_RES, M5_MOE: count 122.
static_assert(GGML_OP_COUNT == 123, "GGML_OP_COUNT has changed - update RPC_PROTO_PATCH_VERSION");
#endif

#define GGML_RPC_MAX_SERVERS       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device);

GGML_BACKEND_API bool ggml_backend_is_rpc(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

GGML_BACKEND_API void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

GGML_BACKEND_API void ggml_backend_rpc_start_server(
        const char * endpoint,
        const char * cache_dir,
        size_t n_threads,
        size_t n_devices,
        ggml_backend_dev_t * devices);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_reg(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);

#ifdef  __cplusplus
}
#endif
