#pragma once

#include "json.h"

#include <cstdint>
#include <string>

// Repair of cut-off tool-call arguments (JSON text that ends early).
//
// Only text that does not parse is ever touched, and only a cut inside a string value is repaired (a cut after a
// complete value, element or pair may have dropped later items, so it is refused). The repair closes the open string
// and appends the missing ']' / '}' in nesting order, nothing else. The result is kept only if it parses to an object and matches the tool's JSON
// schema (types, enums, required properties, additionalProperties: false); otherwise the input is reported as
// rejected and the caller keeps its current behaviour.

enum common_tool_args_status {
    COMMON_TOOL_ARGS_UNCHANGED, // input already parses: returned byte-identical
    COMMON_TOOL_ARGS_REPAIRED,  // input did not parse; the closed text parses and matches the schema
    COMMON_TOOL_ARGS_REJECTED,  // input did not parse and could not be repaired safely
};

struct common_tool_args_result {
    common_tool_args_status status;
    std::string             text; // UNCHANGED: the input; REPAIRED: the repaired text; REJECTED: empty
    std::string             reason; // REJECTED: why
};

// schema: the tool's "parameters" object; a null / non-object schema skips the schema check (parse-only)
common_tool_args_result common_tool_args_repair(const std::string & args, const common_json & schema);

// true if `value` matches `schema` for the subset of JSON Schema used by tool definitions:
// type (string or array of types), enum, const, properties, required, additionalProperties: false, items
bool common_tool_args_schema_match(const common_json & value, const common_json & schema, std::string & why);

// opt-in: LLAMA_TOOL_ARGS_REPAIR=1 enables the repair of cut-off tool-call arguments in requests (default: off,
// because it changes what the server accepts; turning it on by default needs the user's word, row #234)
bool common_tool_args_repair_enabled();

// process-wide counters of repair attempts (for logs and tests)
struct common_tool_args_repair_counts {
    uint64_t n_repaired = 0;
    uint64_t n_rejected = 0;
};
common_tool_args_repair_counts common_tool_args_repair_get_counts();
void common_tool_args_repair_count(common_tool_args_status status);
