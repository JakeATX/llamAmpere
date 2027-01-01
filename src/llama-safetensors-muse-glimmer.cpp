#include "llama-safetensors-muse-glimmer.h"

#include "llama-impl.h"

#include <algorithm>
#include <cstring>
#include <regex>
#include <stdexcept>

namespace {

enum class source_kind {
    PLAIN,     // the checkpoint tensor as it is
    NORM,      // the checkpoint stores weight - 1 for the layer norms
    QK_SCALE,  // made up: head_dim times qk_scale_factor
    ONES,      // made up: head_dim times 1
};

struct source_ref {
    std::string name;
    source_kind kind = source_kind::PLAIN;
};

std::optional<source_ref> map_target(const std::string & prefix, const std::string & target) {
    if (target == "token_embd.weight") return source_ref{ prefix + "embed_tokens.weight" };
    if (target == "output_norm.weight") return source_ref{ prefix + "norm.weight" };
    if (target == "output.weight") return source_ref{ "lm_head.weight" };

    static const std::regex pattern(R"(^blk\.([0-9]+)\.([a-z_]+)\.weight$)");
    std::smatch match;
    if (!std::regex_match(target, match, pattern)) {
        return std::nullopt;
    }
    struct entry { const char * target; const char * source; source_kind kind; };
    static constexpr entry table[] = {
        { "attn_norm",           "input_layernorm",             source_kind::NORM },
        { "post_attention_norm", "post_attention_layernorm",    source_kind::NORM },
        { "ffn_norm",            "pre_feedforward_layernorm",   source_kind::NORM },
        { "post_ffw_norm",       "post_feedforward_layernorm",  source_kind::NORM },
        { "attn_q",              "self_attn.q_proj",            source_kind::PLAIN },
        { "attn_k",              "self_attn.k_proj",            source_kind::PLAIN },
        { "attn_v",              "self_attn.v_proj",            source_kind::PLAIN },
        { "attn_output",         "self_attn.o_proj",            source_kind::PLAIN },
        { "attn_gate",           "self_attn.gate_proj",         source_kind::PLAIN },
        { "attn_q_norm",         nullptr,                       source_kind::QK_SCALE },
        { "attn_k_norm",         nullptr,                       source_kind::ONES },
        { "ffn_gate",            "mlp.gate_proj",               source_kind::PLAIN },
        { "ffn_up",              "mlp.up_proj",                 source_kind::PLAIN },
        { "ffn_down",            "mlp.down_proj",               source_kind::PLAIN },
    };
    for (const entry & e : table) {
        if (match[2] == e.target) {
            return source_ref{ e.source ? prefix + "layers." + match[1].str() + "." + e.source + ".weight" : std::string(), e.kind };
        }
    }
    return std::nullopt;
}

bool made_up(source_kind kind) {
    return kind == source_kind::QK_SCALE || kind == source_kind::ONES;
}

} // namespace

llama_safetensors_muse_glimmer_importer::llama_safetensors_muse_glimmer_importer(
        const std::filesystem::path & model_dir,
        llama_safetensors_json config,
        llama_safetensors_io_mode io_mode) :
    model_dir_(model_dir), config_(std::move(config)) {
    text_ = config_.contains("text_config") ? config_.at("text_config") : config_;
    prefix_ = config_.contains("text_config") ? "model.language_model." : "model.";
    generation_ = std::filesystem::is_regular_file(model_dir_ / "generation_config.json") ?
        llama_safetensors_read_json(model_dir_ / "generation_config.json") : llama_safetensors_json::object();
    tokenizer_ = llama_safetensors_read_model_tokenizer_json(model_dir_);
    chat_template_ = llama_safetensors_read_optional_text(model_dir_ / "chat_template.jinja");
    registry_ = llama_safetensors_registry::load(model_dir_, io_mode);
    quant_ = std::make_unique<llama_safetensors_quant_adapters>(config_, registry_);
    if (std::any_of(registry_.tensors().begin(), registry_.tensors().end(),
            [](const llama_safetensors_tensor & t) { return t.name.rfind("model.vision", 0) == 0; })) {
        LLAMA_LOG_WARN("%s: this folder has vision weights that are not loaded: the model runs without pictures\n", __func__);
    }
}

bool llama_safetensors_muse_glimmer_importer::probe(const llama_safetensors_json & config) {
    const std::string type = config.value("model_type", std::string());
    return type == "muse_glimmer" || type == "muse_glimmer_text";
}

gguf_context * llama_safetensors_muse_glimmer_importer::build_metadata() const {
    llama_safetensors_metadata_sink sink;
    const std::string arch = "muse-glimmer";
    sink.set_string("general.architecture", arch);
    sink.set_string("general.type", "model");
    sink.set_string("general.name",
                    model_dir_.filename().empty() ? "Muse Glimmer Safetensors" : model_dir_.filename().string());
    sink.set_u32("general.file_type", quant_->file_type());
    sink.set_u32("general.quantization_version", 2);
    llama_safetensors_emit_sampling_defaults(sink, generation_);

    const std::string p = arch + ".";
    const auto u32 = [&](const char * key, const char * from) {
        sink.set_u32(p + key, text_.at(from).get<uint32_t>());
    };
    u32("block_count",             "num_hidden_layers");
    u32("context_length",          "max_position_embeddings");
    u32("embedding_length",        "hidden_size");
    if (text_.contains("layer_intermediate_sizes") && !text_.at("layer_intermediate_sizes").is_null()) {
        // narrowed models: one feed-forward size per layer
        const auto sizes = text_.at("layer_intermediate_sizes").get<std::vector<uint32_t>>();
        if (sizes.size() != text_.at("num_hidden_layers").get<size_t>()) {
            throw std::runtime_error("layer_intermediate_sizes needs one entry for each layer");
        }
        sink.set_u32_array(p + "feed_forward_length", sizes.data(), sizes.size());
    } else {
        u32("feed_forward_length", "intermediate_size");
    }
    u32("attention.head_count",    "num_attention_heads");
    u32("attention.head_count_kv", "num_key_value_heads");
    u32("attention.key_length",    "head_dim");
    u32("attention.value_length",  "head_dim");
    u32("attention.sliding_window", "sliding_window");
    const auto & rope = text_.contains("rope_parameters") ? text_.at("rope_parameters") : text_;
    sink.set_f32(p + "rope.freq_base", rope.at("rope_theta").get<float>());
    // q and k stay as stored (rotate-half pairs): reordering their rows would break rotated FITQ blocks
    sink.set_bool(p + "rope.half_layout", true);
    sink.set_f32(p + "attention.layer_norm_rms_epsilon", text_.at("rms_norm_eps").get<float>());
    sink.set_f32(p + "final_logit_softcapping", text_.at("final_logit_softcapping").get<float>());
    sink.set_f32(p + "logit_scale", text_.at("output_multiplier").get<float>());

    const auto types = text_.at("layer_types").get<std::vector<std::string>>();
    std::unique_ptr<bool[]> sliding(new bool[types.size()]);
    for (size_t i = 0; i < types.size(); ++i) {
        sliding[i] = types[i] == "sliding_attention";
    }

    const auto & eos = generation_.contains("eos_token_id") ? generation_.at("eos_token_id") : text_.at("eos_token_id");
    const uint32_t bos = llama_safetensors_first_token_id(
        generation_.contains("bos_token_id") ? generation_.at("bos_token_id") : text_.at("bos_token_id"), "bos_token_id");
    llama_safetensors_bpe_policy policy{
        "gpt-4o", text_.at("vocab_size").get<uint32_t>(), bos,
        llama_safetensors_first_token_id(eos, "eos_token_id"), std::nullopt, false, {}, false,
    };
    llama_safetensors_emit_bpe_tokenizer(sink, tokenizer_, policy, chat_template_);
    // end of turn: the second stop id of the generation config
    if (eos.is_array() && eos.size() > 1) {
        sink.set_u32("tokenizer.ggml.eot_token_id", eos.at(1).get<uint32_t>());
    }

    sink.set_bool_array(p + "attention.sliding_window_pattern", sliding.get(), types.size());
    return sink.release();
}

bool llama_safetensors_muse_glimmer_importer::describe(
        const std::string & target, ggml_type & type, std::array<int64_t, GGML_MAX_DIMS> & ne) const {
    const auto ref = map_target(prefix_, target);
    if (!ref) {
        return false;
    }
    if (made_up(ref->kind)) {
        type = GGML_TYPE_F32;
        ne.fill(1);
        ne[0] = text_.at("head_dim").get<int64_t>();
        return true;
    }
    return llama_safetensors_describe_tensor(registry_, { ref->name, std::nullopt }, type, ne);
}

size_t llama_safetensors_muse_glimmer_importer::tensor_capacity_hint() const {
    return std::max<size_t>(1024, registry_.tensors().size() * 2);
}

void llama_safetensors_muse_glimmer_importer::bind(const std::string &) const {
}

std::optional<llama_model_tensor_file_region> llama_safetensors_muse_glimmer_importer::file_region(
        const ggml_tensor * destination) const {
    const auto ref = map_target(prefix_, destination->name);
    if (!ref || ref->kind != source_kind::PLAIN) {
        return std::nullopt;
    }
    return llama_safetensors_tensor_file_region(registry_, { ref->name, std::nullopt }, destination);
}

bool llama_safetensors_muse_glimmer_importer::load(
        const std::string & target, ggml_tensor * destination, bool check_tensor) const {
    const auto ref = map_target(prefix_, target);
    return ref && ref->kind == source_kind::PLAIN &&
        llama_safetensors_load_tensor_direct(registry_, { ref->name, std::nullopt }, destination, check_tensor);
}

std::vector<uint8_t> llama_safetensors_muse_glimmer_importer::materialize(
        const std::string & target, ggml_type target_type, size_t target_size) const {
    const auto ref = map_target(prefix_, target);
    if (!ref) {
        throw std::runtime_error("unsupported Muse Glimmer target tensor '" + target + "'");
    }
    std::vector<uint8_t> result;
    if (made_up(ref->kind)) {
        const float value = ref->kind == source_kind::ONES ? 1.0f : text_.at("qk_scale_factor").get<float>();
        const std::vector<float> values(text_.at("head_dim").get<size_t>(), value);
        result.resize(values.size() * sizeof(float));
        std::memcpy(result.data(), values.data(), result.size());
    } else {
        result = llama_safetensors_materialize_tensor(
            registry_, *quant_, { ref->name, std::nullopt }, target_type, target_size);
        if (ref->kind == source_kind::NORM) {
            if (target_type != GGML_TYPE_F32) {
                throw std::runtime_error("Muse Glimmer layer norm '" + target + "' is not F32");
            }
            for (size_t i = 0; i < result.size(); i += sizeof(float)) {
                float v;
                std::memcpy(&v, result.data() + i, sizeof(v));
                v += 1.0f;
                std::memcpy(result.data() + i, &v, sizeof(v));
            }
        }
    }
    if (result.size() != target_size) {
        throw std::runtime_error("produced " + std::to_string(result.size()) + " bytes for '" + target +
                                 "', expected " + std::to_string(target_size));
    }
    return result;
}

void llama_safetensors_muse_glimmer_importer::validate_complete() const {
    quant_->validate_complete();
}
