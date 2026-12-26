#pragma once

#include <string>

// Reads every Q4_K weight (blk.* and output.weight, 2D, rows of whole 256 blocks) of a GGUF file on the CPU and checks that
// each 256 block has one (scale, min) pair for all 8 sub-blocks, the condition for the lossless 133 B Q4U layout.
// Returns 1 = all uniform, 0 = at least one non-uniform, 2 = no such weight, -1 = unreadable / split file.
int common_g15_q4k_uniform_scan(const std::string & path, int n_threads, std::string * detail);
