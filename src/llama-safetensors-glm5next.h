// Native .safetensors directory loader & EXL3/EXL3-KFC importer.
// Ported from spiritbuun/buun-llama-cpp (MIT License).
#pragma once

#include "llama-safetensors-importer.h"
#include "llama-safetensors-quant.h"
#include "llama-safetensors.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <map>
#include <mutex>

// Direct source adapter for GLM5-Next (GLM-5.3-Flash). The existing
// llama_model_glm5_next implementation owns the runtime graph, placement, KDA
// recurrence, MLA, the k-pool DSA indexer, mHC residual streams, and MoE caching.
// This class only maps the published EXL3 safetensors contract into
// that model's canonical tensor namespace.
class llama_safetensors_glm5next_importer final : public llama_safetensors_importer {
  public:
    llama_safetensors_glm5next_importer(
        const std::filesystem::path & model_dir,
        llama_safetensors_json config,
        llama_safetensors_io_mode io_mode = llama_safetensors_io_mode::MMAP);

    static bool probe(const llama_safetensors_json & config);
    std::vector<int64_t> expert_group_sizes(const std::string & target) const override;
    bool can_stream(const std::string & target) const override;
    void stream(const std::string & target, const std::function<void(const void *, size_t)> & write) const override;

    gguf_context * build_metadata() const override;
    bool describe(
        const std::string & target_name,
        ggml_type & type,
        std::array<int64_t, GGML_MAX_DIMS> & ne) const override;
    size_t tensor_capacity_hint() const override;
    void bind(const std::string & target_name) const override;
    bool load(const std::string & target_name, ggml_tensor * destination, bool check_tensor) const override;
    std::vector<uint8_t> materialize(
        const std::string & target_name, ggml_type target_type, size_t target_size) const override;
    void validate_complete() const override;

  private:
    // expert ids of one routed projection ("<layer prefix>", "gate_proj"), grouped by EXL3 type
    const std::vector<std::vector<uint32_t>> & partitions(const std::string & prefix, const std::string & projection) const;
    const std::vector<uint32_t> & expert_ids(const std::string & prefix, const std::string & projection, int group) const;
    mutable std::mutex partitions_mutex_;
    mutable std::map<std::string, std::vector<std::vector<uint32_t>>> partitions_;
    std::filesystem::path model_dir_;
    llama_safetensors_json config_;
    llama_safetensors_json generation_;
    llama_safetensors_tokenizer_json tokenizer_;
    std::optional<std::string> chat_template_;
    llama_safetensors_registry registry_;
    std::unique_ptr<llama_safetensors_quant_adapters> quant_;
    uint32_t n_layer_ = 0;
    uint32_t n_mtp_ = 0;
    uint32_t n_expert_ = 0;
};
