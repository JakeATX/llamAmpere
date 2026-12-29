#pragma once

// Console logging for the encoder tools. llama/ggml DEBUG lines (for example the per-node graph input dump printed on
// every graph reserve, thousands of lines per calibration run) are dropped unless -v / --verbose is given. INFO and
// above go to stderr unchanged.

#include "llama.h"

#include <cstdio>
#include <cstring>

namespace amp {

inline bool & amp_log_verbose_flag() {
    static bool verbose = false;
    return verbose;
}

inline void amp_log_filter_cb(ggml_log_level level, const char * text, void * /*user_data*/) {
    static ggml_log_level last = GGML_LOG_LEVEL_INFO; // CONT lines inherit the level of the line they continue
    if (level == GGML_LOG_LEVEL_CONT) {
        level = last;
    } else {
        last = level;
    }
    if (level == GGML_LOG_LEVEL_DEBUG && !amp_log_verbose_flag()) {
        return;
    }
    fputs(text, stderr);
    fflush(stderr);
}

// Install the filter; call first thing in main() so model loading is covered too.
inline void amp_install_log_filter(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-v") == 0 || std::strcmp(argv[i], "--verbose") == 0) {
            amp_log_verbose_flag() = true;
        }
    }
    llama_log_set(amp_log_filter_cb, nullptr);
}

} // namespace amp
