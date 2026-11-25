#pragma once

#include <cstddef>
#include <string>

// fork: --preset auto, one launch command for every card size. The card preset is picked from the model file's
// architecture (the arch table's preset family, common/arch-defaults.cpp) and the smallest GPU's total memory.
// Opt-in: only the value "auto" reaches this code; every other --preset value and a run without --preset are unchanged.

// The preset for a family ("ink", "dense") on a card with gpu_total_mib of memory: the largest listed size class the
// card reaches (24, 16, 12, 10, 8 GB) that has a ready preset of that family. "" = none (card below the 8 GB class).
std::string common_card_preset_auto_pick(const std::string & family, size_t gpu_total_mib);

// Resolve --preset auto for this model file: reads general.architecture and the GPU sizes (the smallest GPU counts;
// GGML_CUDA_VRAM_CAP_MIB, the fit-test cap, counts as the card size when set). Throws std::invalid_argument with the
// reason when no preset can be picked. `why` gets one line for the log.
std::string common_card_preset_auto(const std::string & model_path, std::string & why);
