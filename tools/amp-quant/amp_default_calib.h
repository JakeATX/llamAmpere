#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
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

// General-domain text (the knowledge and RAG seeds, in order) for the KL-polish rollback guard when no --guard-text is given.
std::string build_default_guard_text(size_t min_bytes = 64u * 1024u);

// KL polish splits the underlying examples before repetition or synthetic section headers.
std::vector<std::string> amp_polish_default_docs(bool validation);

// Only explicit boundaries are safe for a holdout. Discard a partial last document at the read cap. Without an explicit
// marker the most frequent blank-line separator splits the text, and neighbouring pieces are regrouped contiguously so
// the parts of one file or article stay on one side of the split.
std::vector<std::string> amp_polish_plain_docs(const std::string & text, bool truncated = false);

// Hashes of every n-token span of toks, used to spot text copied between corpora.
void amp_polish_add_token_spans(const std::vector<int32_t> & toks, size_t n, std::unordered_set<uint64_t> & spans);
// Fraction of the n-token spans of toks present in spans (0 when toks is shorter than n).
double amp_polish_token_span_overlap(const std::vector<int32_t> & toks, size_t n, const std::unordered_set<uint64_t> & spans);

// Partition unique tokenized documents, reserving deep-capable sessions on both sides when requested.
bool amp_polish_partition_docs(
        const std::vector<std::vector<int32_t>> & docs,
        const std::vector<uint8_t> & deep_eligible,
        std::vector<size_t> & train,
        std::vector<size_t> & val);
// Builds structured short/medium (2K-16K) and genuine 100K-depth continuous calibration documents
// following `recipe` (with approximate byte targets ~4.2 bytes/token).
std::vector<AmpCalibSegment> build_calibration_segments(
        size_t total_min_bytes,
        const AmpCalibMixRecipe & recipe);

// Curated seed prompts for `--self-gen` on-policy generation from the target 8-bit/16-bit/NVFP4 model.
std::vector<AmpSelfGenPrompt> get_self_gen_seed_prompts();

// Shared chat-marker detector for Pass-1 calibration and KL polish.
// Extracts role/turn control tags from `chat_template` when provided, checks canonical chat markers
// (including <|message_user|> and <|start|>), and applies a density threshold so incidental JSON
// snippets (e.g. `"role": "user"` inside retrieval payloads) do not false-disable the built-in chat mix.
std::string amp_detect_chat_template_text(
        const std::string & text,
        const char * chat_template = nullptr,
        double min_hits_per_100kb = 2.0);

} // namespace amp
