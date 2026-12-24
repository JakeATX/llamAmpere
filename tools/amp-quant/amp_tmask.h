#pragma once

// EXTREV-MTOKLOSS: score calibration losses only at model-written (assistant) token positions.
//
// Masked calibration text format v1 (written by tools/amp-quant/tmask_build.py):
//   <|amp_doc|>      starts a new document (one agent session). Text before the first marker is document 0.
//   <|amp_tgt|>      starts a span of model-written text (assistant content, tool calls, end-of-turn token).
//   <|/amp_tgt|>     ends that span. Everything outside spans (system, user, tool output, file text, role headers)
//                    is context: it is still run through the model, it is just never a loss target.
// The markers are stripped before tokenization; each span is tokenized on its own (add_special=false,
// parse_special=true) and the pieces are concatenated, so role markers that are real special tokens stay exact.
//
// Off by default everywhere (--tmask). When off, none of this code runs and every output is bit-identical.

#include "amp_cal_engine.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace amp {

inline constexpr const char * AMP_TMASK_DOC = "<|amp_doc|>";
inline constexpr const char * AMP_TMASK_ON  = "<|amp_tgt|>";
inline constexpr const char * AMP_TMASK_OFF = "<|/amp_tgt|>";

struct AmpTmaskSpan {
    std::string text;
    bool        target = false;
};

// True if the text contains any of the three markers.
bool amp_tmask_text_has_markers(const std::string & text);

// Split a masked file into documents on AMP_TMASK_DOC; whitespace-only documents are dropped.
std::vector<std::string> amp_tmask_split_docs(const std::string & text);

// Parse one document into context / target spans. Fails on a nested <|amp_tgt|>, a stray <|/amp_tgt|>,
// or a span left open at the end of the document. Empty spans are dropped.
bool amp_tmask_parse_doc(const std::string & doc, std::vector<AmpTmaskSpan> & out, std::string * err = nullptr);

using AmpTmaskTokenizeFn = std::function<std::vector<llama_token>(const std::string & text)>;

struct AmpTmaskCorpus {
    std::vector<std::vector<llama_token>> docs;     // one entry per document (session)
    std::vector<std::vector<uint8_t>>     docs_tgt; // token-level flag per doc: 1 = token written by the model
    std::vector<llama_token>              flat;     // docs concatenated in order
    std::vector<uint8_t>                  flat_tgt; // token-level flags for `flat`
    uint64_t                              n_tokens = 0;
    uint64_t                              n_target = 0;
};

// Tokenize a whole masked file. Fails if the text has no markers, a document is malformed, or no target token remains.
// The first token of each document is never a target (nothing in the session predicts it).
bool amp_tmask_tokenize_corpus(
        const std::string & text,
        const AmpTmaskTokenizeFn & tokenize,
        AmpTmaskCorpus & out,
        std::string * err = nullptr);

// Same, with the model vocab (add_special=false, parse_special=true, as the unmasked calibration path does).
bool amp_tmask_tokenize_corpus_vocab(
        const llama_vocab * vocab,
        const std::string & text,
        AmpTmaskCorpus & out,
        std::string * err = nullptr);

// Token flags -> logit-position mask. Logits at position i predict token i+1, so m[i] = tgt[i+1]; m[n-1] = 0.
std::vector<uint8_t> amp_tmask_logit_mask(const std::vector<uint8_t> & tok_tgt);

// Repeat (tokens, flags) to at least `min_len` entries exactly like the calibration pools repeat their tokens.
void amp_tmask_repeat_to(std::vector<llama_token> & toks, std::vector<uint8_t> & flags, size_t min_len);

// Pass-2 probe: chunk starts (multiples of p_chunk from pool_off) whose chunk holds >= 1 logit target,
// spread evenly to at most `want_chunks`. `logit_mask` is indexed like the probe pool.
std::vector<size_t> amp_tmask_probe_chunk_starts(
        size_t pool_off,
        size_t pool_len,
        int32_t p_chunk,
        int64_t want_chunks,
        const std::vector<uint8_t> & logit_mask);

// Window starts (multiples of win_len over [0, pool_len - win_len]) holding >= 1 logit target.
// Used by YAQA (fixed seq_len windows). n_target_out = targets inside the returned windows.
std::vector<size_t> amp_tmask_window_starts(
        size_t pool_len,
        int32_t win_len,
        const std::vector<uint8_t> & logit_mask,
        uint64_t * n_target_out = nullptr);

// Count logit targets in [start, start + len) (clamped to the mask).
uint64_t amp_tmask_count(const std::vector<uint8_t> & logit_mask, size_t start, size_t len);

// Pass-2 probe positions restricted to logit targets: per chunk, target positions thinned to >= min_stride apart,
// then the <= 512 budget is spread across chunks like amp_plan_probe_schedule. Positions are ascending.
AmpProbeSchedule amp_plan_probe_schedule_masked(
        const std::vector<size_t> & chunk_starts,
        int32_t chunk_len,
        size_t pool_end_off,
        int32_t min_stride,
        int64_t max_pos_budget,
        const std::vector<uint8_t> & logit_mask);

struct AmpTmaskStats {
    uint64_t n_docs     = 0;
    uint64_t n_tokens   = 0;
    uint64_t n_target   = 0; // token-level
    uint64_t n_spans    = 0;
    double   target_frac = 0.0;
};
AmpTmaskStats amp_tmask_stats(const AmpTmaskCorpus & c);

// Printed once by any tool that reads a calibration file with markers while --tmask is off.
const char * amp_tmask_off_warning();

} // namespace amp
