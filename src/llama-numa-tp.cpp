#include "llama-numa-tp.h"

#include "llama-impl.h"
#include "llama-moe-arena.h"

#include "ggml-backend.h"
#include "../ggml/src/ggml-cpu/numa-tp.h"

const ggml_numa_tp_api * llama_numa_tp() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev == nullptr) {
        return nullptr;
    }
    auto get_api = (ggml_numa_tp_api_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cpu_numa_tp_api");
    const ggml_numa_tp_api * api = get_api ? get_api() : nullptr;
    return api && api->enabled() ? api : nullptr;
}

llama_numa_tp_shards::~llama_numa_tp_shards() {
    for (const void * data : registered) {
        api->unregister(data);
    }
}

void llama_numa_tp_shards::create(const std::vector<std::pair<std::string, ggml_tensor *>> & tensors, bool skip_experts, bool drop_source) {
    api = llama_numa_tp();
    if (api == nullptr) {
        return;
    }

    const int64_t t_start_us = ggml_time_us();

    // the shards are a second copy: keep the usual headroom
    const size_t available = llama_moe_arena::available_memory();
    const size_t headroom  = llama_moe_arena::ram_headroom();
    size_t budget = available == 0 ? SIZE_MAX : available > headroom ? available - headroom : 0;

    registered.reserve(tensors.size()); // push_back must not throw between a registration and its record

    size_t n_bytes   = 0;
    size_t n_row     = 0;
    size_t n_col     = 0;
    size_t n_failed  = 0;
    size_t n_managed = 0;
    for (const auto & [name, tensor] : tensors) {
        ggml_numa_tp_split_dim split;
        if (!api->eligible(tensor, &split)) {
            continue;
        }
        if (skip_experts && name.find("_exps") != std::string::npos) { // also the merged gate_up and the hot/cold banks
            n_managed++;
            continue;
        }
        const size_t size = ggml_nbytes(tensor);
        const ggml_numa_tp_tensor_meta * meta = size <= budget ? api->register_tensor(tensor, split, drop_source) : nullptr;
        if (meta == nullptr) {
            n_failed++;
            continue;
        }
        registered.push_back(tensor->data);
        budget  -= size;
        n_bytes += size;
        (meta->split == GGML_NUMA_TP_SPLIT_COL ? n_col : n_row)++;
    }

    LLAMA_LOG_INFO("llama_model_load: NUMA-TP sharded %zu tensors (%.2f GiB) across %u NUMA nodes (%zu row-split, %zu col-split, mbind=%s) in %.1f s\n",
            registered.size(), n_bytes/1024.0/1024.0/1024.0, api->n_nodes(), n_row, n_col, api->mbind_mode(), (ggml_time_us() - t_start_us)/1e6);
    if (n_managed > 0) {
        LLAMA_LOG_WARN("llama_model_load: NUMA-TP skipped %zu expert tensors that an expert arena, RAM or NVMe tier manages\n", n_managed);
    }
    if (n_failed > 0) {
        LLAMA_LOG_WARN("llama_model_load: NUMA-TP left %zu tensors unsharded: not enough free memory for a second copy\n", n_failed);
    }
}

void llama_numa_tp_shards::invalidate(const std::vector<std::pair<std::string, ggml_tensor *>> & tensors) {
    const ggml_numa_tp_api * api = llama_numa_tp();
    if (api == nullptr) {
        return;
    }
    for (const auto & it : tensors) {
        api->invalidate(it.second->data);
    }
}
