// assert() is the check here: keep it in Release (CI) builds too
#undef NDEBUG

#include "loop-passes.h"
#include "common.h"
#include "llama.h"
#include "server-schema.h"
#include "server-task.h"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

static void expect_parse_throws(const std::string & spec) {
    bool threw = false;
    try {
        (void) common_loop_effort_map::parse(spec);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);
}

static void test_default_effort_mapping() {
    const common_loop_effort_map map;

    // 3-pass looped adapter (min=1, default=3, max=3)
    assert(map.resolve(0, "",        1, 3, 3) == 3); // omitted -> preserves model default
    assert(map.resolve(0, "none",    1, 3, 3) == 1);
    assert(map.resolve(0, "off",     1, 3, 3) == 1);
    assert(map.resolve(0, "minimal", 1, 3, 3) == 1);
    assert(map.resolve(0, "low",     1, 3, 3) == 1);
    assert(map.resolve(0, "medium",  1, 3, 3) == 2);
    assert(map.resolve(0, "high",    1, 3, 3) == 3);
    assert(map.resolve(0, "xhigh",   1, 3, 3) == 3);
    assert(map.resolve(0, "max",     1, 3, 3) == 3);

    // Case-insensitive + whitespace trimming
    assert(map.resolve(0, " LOW ",    1, 3, 3) == 1);
    assert(map.resolve(0, "Medium",   1, 3, 3) == 2);
    assert(map.resolve(0, "  HIGH\t", 1, 3, 3) == 3);

    // Unknown effort falls back cleanly to model default
    assert(map.resolve(0, "custom-unknown", 1, 3, 3) == 3);

    // 4-pass looped adapter (min=1, default=4, max=4)
    assert(map.resolve(0, "",       1, 4, 4) == 4);
    assert(map.resolve(0, "low",    1, 4, 4) == 1);
    assert(map.resolve(0, "medium", 1, 4, 4) == 2);
    assert(map.resolve(0, "high",   1, 4, 4) == 3);
    assert(map.resolve(0, "xhigh",  1, 4, 4) == 4);
    assert(map.resolve(0, "max",    1, 4, 4) == 4);

    // 2-pass looped adapter clamps high/xhigh to max=2
    assert(map.resolve(0, "",       1, 2, 2) == 2);
    assert(map.resolve(0, "low",    1, 2, 2) == 1);
    assert(map.resolve(0, "medium", 1, 2, 2) == 2);
    assert(map.resolve(0, "high",   1, 2, 2) == 2);
    assert(map.resolve(0, "xhigh",  1, 2, 2) == 2);

    // Non-looped model (min=1, default=1, max=1) always stays 1
    assert(map.resolve(0, "high", 1, 1, 1) == 1);
    assert(map.resolve(4, "high", 1, 1, 1) == 1);

    // Fixed-pass non-varying looped model (min=3, default=3, max=3) always stays 3
    assert(map.resolve(0, "low",  3, 3, 3) == 3);
    assert(map.resolve(1, "none", 3, 3, 3) == 3);
}

static void test_explicit_numeric_override_and_clamping() {
    const common_loop_effort_map map;

    // Explicit loop_passes takes precedence over reasoning_effort
    assert(map.resolve(1, "high",   1, 3, 3) == 1);
    assert(map.resolve(2, "none",   1, 3, 3) == 2);
    assert(map.resolve(3, "low",    1, 3, 3) == 3);

    // Out-of-bounds values clamp strictly to [min, max]
    assert(map.resolve(99, "low",   1, 3, 3) == 3);
    assert(map.resolve(1,  "high",  2, 3, 4) == 2);
    assert(map.resolve(10, "",      2, 3, 4) == 4);

    // 0 falls back to reasoning_effort / default
    assert(map.resolve(0, "medium", 1, 3, 3) == 2);
    assert(map.resolve(0, "",       1, 3, 3) == 3);
}

static void test_custom_effort_map_parsing() {
    // Issue #182 profile: adapter stays resident at 1 pass by default, 2 on high, 3 on xhigh
    const auto map = common_loop_effort_map::parse("default=1, none=1, low=1, medium=1, high=2, xhigh=3");
    assert(map.default_passes == 1);
    assert(map.resolve(0, "",        1, 4, 4) == 1);
    assert(map.resolve(0, "none",    1, 4, 4) == 1);
    assert(map.resolve(0, "off",     1, 4, 4) == 1); // alias -> none
    assert(map.resolve(0, "minimal", 1, 4, 4) == 1); // alias -> low
    assert(map.resolve(0, "low",     1, 4, 4) == 1);
    assert(map.resolve(0, "medium",  1, 4, 4) == 1);
    assert(map.resolve(0, "high",    1, 4, 4) == 2);
    assert(map.resolve(0, "xhigh",   1, 4, 4) == 3);
    assert(map.resolve(0, "max",     1, 4, 4) == 3); // alias -> xhigh
    // Explicit override still beats custom map
    assert(map.resolve(4, "low",     1, 4, 4) == 4);
    // Custom map values also clamp to loaded adapter max
    assert(map.resolve(0, "xhigh",   1, 2, 2) == 2);

    // Invalid map specs are rejected cleanly
    expect_parse_throws("low");
    expect_parse_throws("=2");
    expect_parse_throws("low=");
    expect_parse_throws("low=0");
    expect_parse_throws("low=-1");
    expect_parse_throws("low=abc");
    expect_parse_throws("low=2x");
    expect_parse_throws("turbo=2");
}

static void test_server_schema_request_parsing() {
    common_params base;
    base.n_parallel = 2;
    const std::vector<llama_logit_bias> empty_eog;

    // Default omitted request
    {
        const auto tp = server_schema::eval_llama_cmpl_schema(nullptr, base, empty_eog, json::object());
        assert(tp.loop_passes == 0);
        assert(tp.reasoning_effort.empty());
    }

    // reasoning_effort only
    {
        const json req = { {"reasoning_effort", "high"} };
        const auto tp = server_schema::eval_llama_cmpl_schema(nullptr, base, empty_eog, req);
        assert(tp.loop_passes == 0);
        assert(tp.reasoning_effort == "high");
    }

    // explicit loop_passes + reasoning_effort
    {
        const json req = { {"reasoning_effort", "low"}, {"loop_passes", 2} };
        const auto tp = server_schema::eval_llama_cmpl_schema(nullptr, base, empty_eog, req);
        assert(tp.loop_passes == 2);
        assert(tp.reasoning_effort == "low");
        assert(tp.to_json(false).at("loop_passes").get<int32_t>() == 2);
        assert(tp.to_json(true).at("loop_passes").get<int32_t>() == 2);
    }

    // n_loop_passes alias
    {
        const json req = { {"n_loop_passes", 3} };
        const auto tp = server_schema::eval_llama_cmpl_schema(nullptr, base, empty_eog, req);
        assert(tp.loop_passes == 3);
    }

    // Negative loop_passes rejected by hard limit [0, INT32_MAX]
    {
        bool threw = false;
        try {
            const json req = { {"loop_passes", -1} };
            (void) server_schema::eval_llama_cmpl_schema(nullptr, base, empty_eog, req);
        } catch (const std::exception &) {
            threw = true;
        }
        assert(threw);
    }

    // Null model/context C API safety
    assert(llama_model_loop_passes_min(nullptr)     == 1);
    assert(llama_model_loop_passes_default(nullptr) == 1);
    assert(llama_model_loop_passes_max(nullptr)     == 1);
    assert(llama_set_loop_passes(nullptr, 2)        == 1);
    assert(llama_get_loop_passes(nullptr)           == 1);
}

int main() {
    test_default_effort_mapping();
    test_explicit_numeric_override_and_clamping();
    test_custom_effort_map_parsing();
    test_server_schema_request_parsing();
    std::printf("test-loop-passes: all tests passed\n");
    return 0;
}
