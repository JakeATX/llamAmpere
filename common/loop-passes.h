#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

// Dynamic loop-adapter pass scaling (Issue #182):
// Resolves per-request loop pass count from an explicit numeric override
// (`loop_passes` / `n_loop_passes`) or OpenAI-compatible `reasoning_effort`,
// with optional server-wide override map (`--loop-effort-map`).
// When neither is provided and no `default=N` entry is configured, returns the
// model's own default pass count unchanged (zero behavior change when unused).
struct common_loop_effort_map {
    int32_t default_passes = 0; // 0 = model default; > 0 = override when request omits effort/loop_passes
    std::unordered_map<std::string, int32_t> effort_to_passes;

    static std::string normalize_key(const std::string & s) {
        size_t b = 0;
        size_t e = s.size();
        while (b < e && std::isspace((unsigned char) s[b])) {
            ++b;
        }
        while (e > b && std::isspace((unsigned char) s[e - 1])) {
            --e;
        }
        std::string out;
        out.reserve(e - b);
        for (size_t i = b; i < e; ++i) {
            out.push_back((char) std::tolower((unsigned char) s[i]));
        }
        return out;
    }

    static bool is_known_effort_key(const std::string & key) {
        return key == "default" || key == "none" || key == "off" ||
               key == "minimal" || key == "low" || key == "medium" ||
               key == "high" || key == "xhigh" || key == "max";
    }

    static common_loop_effort_map parse(const std::string & spec) {
        common_loop_effort_map out;
        size_t pos = 0;
        while (pos < spec.size()) {
            const size_t comma = spec.find(',', pos);
            const std::string item = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            pos = comma == std::string::npos ? spec.size() : comma + 1;

            const std::string trimmed = normalize_key(item);
            if (trimmed.empty()) {
                continue;
            }
            const size_t eq = trimmed.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= trimmed.size()) {
                throw std::invalid_argument("--loop-effort-map: expected key=N entry, got '" + item + "'");
            }
            const std::string key = normalize_key(trimmed.substr(0, eq));
            const std::string val_str = normalize_key(trimmed.substr(eq + 1));
            if (!is_known_effort_key(key)) {
                throw std::invalid_argument("--loop-effort-map: unknown level '" + key +
                        "' (expected default, none, off, minimal, low, medium, high, xhigh, max)");
            }
            int64_t val = 0;
            try {
                size_t end_idx = 0;
                val = std::stoll(val_str, &end_idx, 10);
                if (end_idx != val_str.size()) {
                    throw std::invalid_argument("trailing characters");
                }
            } catch (const std::exception &) {
                throw std::invalid_argument("--loop-effort-map: invalid pass count '" + val_str + "' for '" + key + "'");
            }
            if (val < 1 || val > std::numeric_limits<int32_t>::max()) {
                throw std::invalid_argument("--loop-effort-map: pass count for '" + key + "' must be >= 1, got " + val_str);
            }
            if (key == "default") {
                out.default_passes = (int32_t) val;
            } else {
                out.effort_to_passes[key] = (int32_t) val;
            }
        }
        return out;
    }

    int32_t resolve(
            int32_t             explicit_loop_passes,
            const std::string & reasoning_effort,
            int32_t             min_passes,
            int32_t             model_default_passes,
            int32_t             max_passes) const {
        const int32_t lo  = std::max<int32_t>(1, min_passes);
        const int32_t hi  = std::max<int32_t>(lo, max_passes);
        const int32_t def = std::clamp<int32_t>(model_default_passes, lo, hi);

        if (lo == hi) {
            return def;
        }

        if (explicit_loop_passes > 0) {
            return std::clamp<int32_t>(explicit_loop_passes, lo, hi);
        }

        const std::string key = normalize_key(reasoning_effort);
        if (!key.empty()) {
            auto it = effort_to_passes.find(key);
            if (it == effort_to_passes.end()) {
                if (key == "off") {
                    it = effort_to_passes.find("none");
                } else if (key == "none") {
                    it = effort_to_passes.find("off");
                } else if (key == "minimal") {
                    it = effort_to_passes.find("low");
                } else if (key == "max") {
                    it = effort_to_passes.find("xhigh");
                } else if (key == "xhigh") {
                    it = effort_to_passes.find("max");
                }
            }
            if (it != effort_to_passes.end()) {
                return std::clamp<int32_t>(it->second, lo, hi);
            }
            if (key == "none" || key == "off" || key == "minimal" || key == "low") {
                return std::clamp<int32_t>(1, lo, hi);
            }
            if (key == "medium") {
                return std::clamp<int32_t>(2, lo, hi);
            }
            if (key == "high") {
                return std::clamp<int32_t>(3, lo, hi);
            }
            if (key == "xhigh" || key == "max") {
                return hi;
            }
        }

        if (default_passes > 0) {
            return std::clamp<int32_t>(default_passes, lo, hi);
        }
        return def;
    }
};
