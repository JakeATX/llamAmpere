#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace amp {

// Calibration domain & context-depth recipe.
// Default (v2): 40% Coding / 25% Agentic / 20% General Knowledge / 15% RAG,
// with 10% of total tokens processed in continuous 100K-depth sequences (50/50 Coding & Agentic).
struct AmpCalibMixRecipe {
    double  frac_coding    = 0.40;
    double  frac_agentic   = 0.25;
    double  frac_knowledge = 0.20;
    double  frac_rag       = 0.15;
    double  frac_deep_100k = 0.10;   // Share of total budget allocated to continuous deep-context sequences
    int32_t deep_ctx_len   = 100000; // Target continuous token depth (clamped to model's n_ctx_train)
    bool    legacy_uniform = false;  // True -> legacy 25/25/25/25 short-chunk control mix
};

struct AmpChatTurn {
    std::string role;    // "system", "user", or "assistant"
    std::string content;
};

struct AmpCalibSegment {
    std::string              domain;     // "coding", "agentic", "knowledge", "rag", "self_gen"
    bool                     is_deep = false;
    std::string              text;       // Plain-text fallback when chat template is unavailable
    std::vector<AmpChatTurn> chat_turns; // Structured multi-turn chat sequence for native templating
};

struct AmpSelfGenPrompt {
    std::string domain;
    std::string system_prompt;
    std::string user_prompt;
};

// Builds a deterministic, permissive, multi-domain calibration corpus (40% coding, 25% agentic,
// 20% general knowledge, 15% RAG) of at least `min_bytes`.
// Zero external files or network downloads required for out-of-the-box quantization.
std::string build_default_calibration_corpus(size_t min_bytes = 512u * 1024u);

// Builds structured short/medium (2K-16K) and genuine 100K-depth continuous calibration documents
// following `recipe` (with approximate byte targets ~4.2 bytes/token).
std::vector<AmpCalibSegment> build_calibration_segments(
        size_t total_min_bytes,
        const AmpCalibMixRecipe & recipe);

// Curated seed prompts for `--self-gen` on-policy generation from the target 8-bit/16-bit/NVFP4 model.
std::vector<AmpSelfGenPrompt> get_self_gen_seed_prompts();

} // namespace amp
