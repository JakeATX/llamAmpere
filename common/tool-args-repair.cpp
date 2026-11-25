#include "tool-args-repair.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>

// Length of the trailing incomplete UTF-8 sequence in s (0 if the text ends on a whole character).
static size_t utf8_incomplete_tail(const std::string & s) {
    size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; back++) {
        const unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) {
            continue; // continuation byte, keep looking for the lead byte
        }
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) {
            need = 2;
        } else if ((c & 0xF0) == 0xE0) {
            need = 3;
        } else if ((c & 0xF8) == 0xF0) {
            need = 4;
        }
        return need > back ? back : 0;
    }
    return 0;
}

common_tool_args_result common_tool_args_repair(const std::string & args, const common_json & schema) {
    // Text that parses today is never changed.
    if (!common_json::parse_no_throw(args).is_discarded()) {
        return { COMMON_TOOL_ARGS_UNCHANGED, args, "" };
    }

    // Walk the text with a minimal JSON lexer: bracket stack, string state, escape state.
    std::vector<char> stack;
    bool   in_string    = false;
    bool   escape       = false;
    size_t escape_start = 0;   // position of the backslash of an escape in progress
    int    unicode_left = 0;   // hex digits still expected after "\u"
    for (size_t i = 0; i < args.size(); i++) {
        const char c = args[i];
        if (in_string) {
            if (unicode_left > 0) {
                unicode_left--;
                continue;
            }
            if (escape) {
                escape = false;
                if (c == 'u') {
                    unicode_left = 4;
                }
                continue;
            }
            if (c == '\\') {
                escape       = true;
                escape_start = i;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        switch (c) {
            case '"': in_string = true; break;
            case '{': stack.push_back('}'); break;
            case '[': stack.push_back(']'); break;
            case '}':
            case ']':
                if (stack.empty() || stack.back() != c) {
                    return { COMMON_TOOL_ARGS_REJECTED, "", "unbalanced closing bracket" };
                }
                stack.pop_back();
                break;
            default: break;
        }
    }

    if (stack.empty() && !in_string) {
        // Balanced but still invalid (bad literal, stray text, trailing comma ...): not a cut-off, leave it alone.
        return { COMMON_TOOL_ARGS_REJECTED, "", "not a cut-off: brackets balanced" };
    }
    if (stack.empty() || stack.front() != '}') {
        return { COMMON_TOOL_ARGS_REJECTED, "", "arguments are not an object" };
    }

    if (!in_string) {
        // A cut right after digits may have dropped more digits ("12" of "125"): the closed text would parse with a
        // silently different number, which no schema check can catch, so it is not repaired.
        // The last token is a number only if it starts with a digit or '-' ("1e" is, the 'e' ending "false" or
        // "true" is not).
        const size_t last = args.find_last_not_of(" \t\r\n");
        if (last != std::string::npos) {
            size_t first = last;
            while (first > 0 && strchr("0123456789.eE+-", args[first - 1]) != nullptr) {
                first--;
            }
            if (strchr("0123456789.eE+-", args[last]) != nullptr && strchr("0123456789-", args[first]) != nullptr) {
                return { COMMON_TOOL_ARGS_REJECTED, "", "cut inside a number" };
            }
        }
        // Any other cut outside a string (right after a complete value, array element or key/value pair, or right
        // after an opening bracket) may have dropped later array items or optional properties, which no schema check
        // can see: not repaired. Only a cut inside a string value is closed.
        return { COMMON_TOOL_ARGS_REJECTED, "", "cut outside a string value: later items may be missing" };
    }

    std::string out = args;
    if (in_string) {
        if (escape || unicode_left > 0) {
            out.resize(escape_start); // drop the incomplete escape sequence
        }
        out.resize(out.size() - utf8_incomplete_tail(out));
        out += '"';
    }
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
        out += *it;
    }

    common_json parsed = common_json::parse_no_throw(out);
    if (parsed.is_discarded()) {
        return { COMMON_TOOL_ARGS_REJECTED, "", "closed text does not parse" };
    }
    if (!parsed.is_object()) {
        return { COMMON_TOOL_ARGS_REJECTED, "", "arguments are not an object" };
    }
    std::string why;
    if (schema.is_object() && !common_tool_args_schema_match(parsed, schema, why)) {
        return { COMMON_TOOL_ARGS_REJECTED, "", "schema: " + why };
    }
    return { COMMON_TOOL_ARGS_REPAIRED, out, "" };
}

static bool type_matches(const common_json & value, const std::string & type) {
    if (type == "string")  return value.is_string();
    if (type == "integer") return value.is_number_integer();
    if (type == "number")  return value.is_number();
    if (type == "boolean") return value.is_boolean();
    if (type == "array")   return value.is_array();
    if (type == "object")  return value.is_object();
    if (type == "null")    return value.is_null();
    return true; // unknown type keyword: do not reject on it
}

bool common_tool_args_schema_match(const common_json & value, const common_json & schema, std::string & why) {
    if (!schema.is_object()) {
        return true;
    }
    if (schema.contains("type")) {
        const common_json & t = schema.at("type");
        bool ok = false;
        if (t.is_string()) {
            ok = type_matches(value, t.get<std::string>());
        } else if (t.is_array()) {
            for (size_t i = 0; i < t.size() && !ok; i++) {
                ok = t.at(i).is_string() && type_matches(value, t.at(i).get<std::string>());
            }
        } else {
            ok = true;
        }
        if (!ok) {
            why = "type mismatch, expected " + t.dump() + ", got " + value.dump();
            return false;
        }
    }
    if (schema.contains("enum") && schema.at("enum").is_array()) {
        const common_json & e = schema.at("enum");
        bool found = false;
        for (size_t i = 0; i < e.size() && !found; i++) {
            found = e.at(i).dump() == value.dump();
        }
        if (!found) {
            why = "value " + value.dump() + " not in enum";
            return false;
        }
    }
    if (schema.contains("const") && schema.at("const").dump() != value.dump()) {
        why = "value " + value.dump() + " differs from const";
        return false;
    }
    if (value.is_object()) {
        const bool has_props = schema.contains("properties") && schema.at("properties").is_object();
        if (schema.contains("required") && schema.at("required").is_array()) {
            const common_json & req = schema.at("required");
            for (size_t i = 0; i < req.size(); i++) {
                if (req.at(i).is_string() && !value.contains(req.at(i).get<std::string>())) {
                    why = "missing required property \"" + req.at(i).get<std::string>() + "\"";
                    return false;
                }
            }
        }
        const bool closed = schema.contains("additionalProperties") && schema.at("additionalProperties").is_boolean() &&
                            !schema.at("additionalProperties").get<bool>();
        for (const auto & [k, v] : value.items()) {
            if (has_props && schema.at("properties").contains(k)) {
                if (!common_tool_args_schema_match(v, schema.at("properties").at(k), why)) {
                    why = "\"" + k + "\": " + why;
                    return false;
                }
            } else if (closed) {
                why = "unexpected property \"" + k + "\"";
                return false;
            }
        }
    }
    if (value.is_array() && schema.contains("items") && schema.at("items").is_object()) {
        for (size_t i = 0; i < value.size(); i++) {
            if (!common_tool_args_schema_match(value.at(i), schema.at("items"), why)) {
                why = "[" + std::to_string(i) + "]: " + why;
                return false;
            }
        }
    }
    return true;
}

bool common_tool_args_repair_enabled() {
    const char * env = getenv("LLAMA_TOOL_ARGS_REPAIR");
    return env != nullptr && strcmp(env, "1") == 0;
}

static std::atomic<uint64_t> g_n_repaired{0};
static std::atomic<uint64_t> g_n_rejected{0};

common_tool_args_repair_counts common_tool_args_repair_get_counts() {
    return { g_n_repaired.load(), g_n_rejected.load() };
}

void common_tool_args_repair_count(common_tool_args_status status) {
    if (status == COMMON_TOOL_ARGS_REPAIRED) {
        g_n_repaired++;
    } else if (status == COMMON_TOOL_ARGS_REJECTED) {
        g_n_rejected++;
    }
}
