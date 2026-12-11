// CPU unit test for SORTKEYS (LLAMA_SERVER_TOOL_SORTKEYS): recursive key sort of tool parameter schemas.

#include "server-common.h"

#include <cstdio>
#include <string>

static int g_failures = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_failures++;                                        \
        }                                                        \
    } while (0)

int main() {
    // same schema, two client key orders
    const json a = json::parse(R"([{"type":"function","function":{"name":"run","description":"d","parameters":
        {"type":"object","properties":{"zeta":{"type":"string","enum":["b","a"]},"alpha":{"items":{"type":"integer","minimum":0},"type":"array"}},
         "required":["zeta","alpha"]}}}])");
    const json b = json::parse(R"([{"function":{"parameters":
        {"required":["zeta","alpha"],"properties":{"alpha":{"type":"array","items":{"minimum":0,"type":"integer"}},"zeta":{"enum":["b","a"],"type":"string"}},
         "type":"object"},"description":"d","name":"run"},"type":"function"}])");

    json ta = a, tb = b;
    CHECK(server_tools_sort_keys(ta), "sort a returned false");
    CHECK(server_tools_sort_keys(tb), "sort b returned false");
    const std::string pa = ta[0]["function"]["parameters"].dump();
    const std::string pb = tb[0]["function"]["parameters"].dump();
    CHECK(pa == pb, "parameters differ after sort:\n%s\n%s", pa.c_str(), pb.c_str());
    const std::string want = R"({"properties":{"alpha":{"items":{"minimum":0,"type":"integer"},"type":"array"},"zeta":{"enum":["b","a"],"type":"string"}},"required":["zeta","alpha"],"type":"object"})";
    CHECK(pa == want, "unexpected sorted form:\n%s", pa.c_str());

    // without the sort the two orders render differently (the drift the flag removes)
    CHECK(a[0]["function"]["parameters"].dump() != b[0]["function"]["parameters"].dump(), "inputs already identical");

    // arrays keep order, scalars untouched, idempotent
    const json arr = json::parse(R"([3,{"b":1,"a":[2,1]},"x"])");
    CHECK(server_json_sort_keys(arr).dump() == R"([3,{"a":[2,1],"b":1},"x"])", "array case: %s", server_json_sort_keys(arr).dump().c_str());
    CHECK(server_json_sort_keys(server_json_sort_keys(arr)).dump() == server_json_sort_keys(arr).dump(), "not idempotent");

    // tools without parameters / non-array input: no change, returns false
    json np = json::parse(R"([{"type":"function","function":{"name":"x"}}])");
    const std::string np0 = np.dump();
    CHECK(!server_tools_sort_keys(np) && np.dump() == np0, "no-parameters tool changed");
    json nul;
    CHECK(!server_tools_sort_keys(nul), "null tools returned true");

    // only "parameters" is touched: function key order stays as sent
    CHECK(tb[0].dump().rfind(R"({"function":{"parameters":)", 0) == 0, "outer order changed: %s", tb[0].dump().c_str());

    if (g_failures) {
        fprintf(stderr, "test-server-sortkeys: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test-server-sortkeys: OK\n");
    return 0;
}
