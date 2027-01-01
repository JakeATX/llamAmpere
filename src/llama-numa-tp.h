#pragma once

#include <string>
#include <utility>
#include <vector>

struct ggml_tensor;
struct ggml_numa_tp_api;

// shard functions of the CPU backend, nullptr unless --numa tp is on and there is more than one node
const ggml_numa_tp_api * llama_numa_tp();

// node-local shards of the CPU weights of one model
class llama_numa_tp_shards {
public:
    llama_numa_tp_shards() = default;
    llama_numa_tp_shards(const llama_numa_tp_shards &) = delete;
    llama_numa_tp_shards & operator=(const llama_numa_tp_shards &) = delete;
    ~llama_numa_tp_shards();

    // skip_experts: the expert data is managed elsewhere and may move
    // drop_source: the tensors live in file mappings that nothing but the CPU backend reads after the copy
    void create(const std::vector<std::pair<std::string, ggml_tensor *>> & tensors, bool skip_experts, bool drop_source);

    // Back to the original weights for every model that shares one of the tensors. They stay unsharded until all of these
    // models are freed, so that no new shard is copied from weights that keep changing.
    static void invalidate(const std::vector<std::pair<std::string, ggml_tensor *>> & tensors);

private:
    const ggml_numa_tp_api * api = nullptr;
    std::vector<const void *> registered;
};
