#pragma once

#include "ggml.h"

// fork: MUL_MAT_ID words 0..3 hold precision and hints, 4..5 hold the expert window.
static constexpr int GGML_MMID_NANO_PARAM = 6;
static constexpr int32_t GGML_MMID_NANO_TAG = 0x4e4d3201;
