#include "preset-auto.h"

#include "arch-defaults.h"
#include "common.h"
#include "preset.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

std::string common_card_preset_auto_pick(const std::string & family, size_t gpu_total_mib) {
    // class floors in MiB: 24 GB as the arch table's 24 GB class (23,552); the others 256 MiB under the nominal size,
    // which covers the totals drivers report for 16, 12, 10 and 8 GB cards
    static const struct { int gb; size_t floor_mib; } classes[] = {
        {24, 23552}, {16, 16128}, {12, 12032}, {10, 9984}, {8, 7936},
    };
    if (family.empty()) {
        return {};
    }
    for (const auto & c : classes) {
        if (gpu_total_mib < c.floor_mib) {
            continue;
        }
        const std::string name = std::to_string(c.gb) + family;
        try {
            if (common_card_preset_get(name).pending.empty()) {
                return name;
            }
        } catch (const std::invalid_argument &) {
            // this family has no preset of that size (for example 16ink): the next smaller class fits the card too
        }
    }
    return {};
}

std::string common_card_preset_auto(const std::string & model_path, std::string & why) {
    std::error_code ec;
    if (model_path.empty() || !std::filesystem::is_regular_file(model_path, ec)) {
        throw std::invalid_argument("--preset auto needs a local model file (-m FILE) to read its architecture; "
                                    "with a download (-hf) name the card preset yourself, e.g. --preset 24dense");
    }
    const std::string arch = common_arch_of_model(model_path);
    // the table lists one preset per family and card class ("24ink", "12dense"): the family is the name without the size
    std::string family = common_arch_best_preset(arch, true);
    if (family.empty()) {
        family = common_arch_best_preset(arch, false);
    }
    family.erase(0, std::min(family.find_first_not_of("0123456789"), family.size()));
    if (family.empty()) {
        throw std::invalid_argument("--preset auto: no card preset for architecture '" + arch + "' (" + model_path +
                                    "); run without --preset or name one");
    }
    ggml_backend_load_all();
    size_t mib = common_arch_min_gpu_total_mib(common_params());
    if (const char * cap = std::getenv("GGML_CUDA_VRAM_CAP_MIB"); cap && std::atoll(cap) > 0 && mib > 0) {
        mib = std::min(mib, (size_t) std::atoll(cap));
    }
    if (mib == 0) {
        throw std::invalid_argument("--preset auto: no GPU found; the card presets need one");
    }
    const std::string name = common_card_preset_auto_pick(family, mib);
    if (name.empty()) {
        throw std::invalid_argument("--preset auto: the smallest GPU has " + std::to_string(mib) +
                                    " MiB, below the 8 GB class; no card preset fits");
    }
    why = "architecture " + arch + ", smallest GPU " + std::to_string(mib) + " MiB";
    return name;
}
