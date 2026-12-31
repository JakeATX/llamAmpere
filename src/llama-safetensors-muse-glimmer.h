// Native safetensors adapter for the Muse Glimmer text model (model_type muse_glimmer).
// Graph and placement belong to llama_model_muse_glimmer.
#pragma once

#include "llama-safetensors-importer.h"
#include "llama-safetensors-metadata.h"
#include "llama-safetensors-quant.h"
#include "llama-safetensors-tensor.h"
#include "llama-safetensors.h"

#include <filesystem>
#include <memory>
#include <optional>

class llama_safetensors_muse_glimmer_importer final : public llama_safetensors_importer {
  public:
    llama_safetensors_muse_glimmer_importer(
        const std::filesystem::path & model_dir,
        llama_safetensors_json config,
        llama_safetensors_io_mode io_mode = llama_safetensors_io_mode::MMAP);

    static bool probe(const llama_safetensors_json & config);

    gguf_context * build_metadata() const override;
    bool describe(const std::string & target_name, ggml_type & type,
                  std::array<int64_t, GGML_MAX_DIMS> & ne) const override;
    size_t tensor_capacity_hint() const override;
    void bind(const std::string & target_name) const override;
    bool load(const std::string & target_name, ggml_tensor * destination, bool check_tensor) const override;
    std::vector<uint8_t> materialize(const std::string & target_name, ggml_type target_type,
                                     size_t target_size) const override;
    std::optional<llama_model_tensor_file_region> file_region(const ggml_tensor * destination) const override;
    void validate_complete() const override;

  private:
    std::filesystem::path model_dir_;
    llama_safetensors_json config_;
    llama_safetensors_json text_;
    llama_safetensors_json generation_;
    llama_safetensors_tokenizer_json tokenizer_;
    std::optional<std::string> chat_template_;
    llama_safetensors_registry registry_;
    std::unique_ptr<llama_safetensors_quant_adapters> quant_;
    std::string prefix_;
};
