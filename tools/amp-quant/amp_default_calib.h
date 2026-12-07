#pragma once

#include <cstddef>
#include <string>

namespace amp {

// Builds a deterministic, permissive, multi-domain calibration corpus (coding, agentic tool traces,
// technical RAG/documentation, mathematical reasoning, and general prose) of at least `min_bytes`.
// Zero external files or network downloads required for out-of-the-box quantization.
std::string build_default_calibration_corpus(size_t min_bytes = 512u * 1024u);

} // namespace amp
