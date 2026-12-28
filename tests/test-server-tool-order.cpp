// The argument order of returning tool calls (tools/server/server-tool-order.h): a reordered call gets the model's order back,
// every value keeps the client's text, and a call that is not certainly the same stays as it was sent.

#include "server-tool-order.h"

#include <cstdio>
#include <random>

using server_tool_order::memory;

static int n_fail = 0;

static void check(const char * what, memory & m, const std::string & id, const std::string & name, const std::string & sent, const std::string & want) {
    std::string    got   = sent;
    const bool     moved = m.restore(id, name, got);
    if (got != want || moved != (sent != want)) {
        printf("FAIL %s\n  sent %s\n  got  %s\n  want %s\n", what, sent.c_str(), got.c_str(), want.c_str());
        n_fail++;
    }
}

// random nested value; `style` changes blanks, number and string spelling, `shuffle` the member order
struct val {
    char kind;
    int  leaf;
    std::vector<std::pair<int, val>> sub; // key number -> value
};

static val make(std::mt19937 & g, int depth) {
    val v { 'l', (int) (g() % 8), {} };
    const int r = (int) (g() % 10);
    if (depth == 0 || (depth < 4 && r < 5)) {
        v.kind = depth == 0 || r < 3 ? '{' : '[';
        const int n = (int) (g() % 6);
        std::vector<int> keys = { 0, 1, 2, 3, 4, 5, 6, 7 };
        std::shuffle(keys.begin(), keys.end(), g);
        for (int i = 0; i < n; ++i) { v.sub.push_back({ keys[i], make(g, depth + 1) }); }
    }
    return v;
}

static std::string text(const val & v, bool client) {
    static const char * keys[][2] = { { "\"path\"", "\"path\"" }, { "\"a\"", "\"\\u0061\"" }, { "\"b\"", "\"b\"" }, { "\"\u00e9t\u00e9\"", "\"\\u00e9t\\u00E9\"" },
        { "\"\u6587\u4ef6\"", "\"\u6587\u4ef6\"" }, { "\"\"", "\"\"" }, { "\"x\\\"y\"", "\"x\\\"y\"" }, { "\"\U0001F600\"", "\"\\ud83d\\ude00\"" } };
    static const char * leaf[][2] = { { "1.0", "1" }, { "-0.5", "-5e-1" }, { "true", "true" }, { "null", "null" }, { "12345678901234567890", "12345678901234567890" },
        { "\"line\\n{\\\"a\\\": 1, \\\"b\\\"\"", "\"line\\u000a{\\\"a\\\": 1, \\\"b\\\"\"" }, { "\"\u041f\u0440\u0438\u0432\u0435\u0442 \u4f60\u597d\"", "\"\u041f\u0440\u0438\u0432\u0435\u0442 \u4f60\u597d\"" }, { "1e3", "1000" } };
    if (v.kind == 'l') { return leaf[v.leaf][client]; }
    std::string o(1, v.kind);
    for (size_t i = 0; i < v.sub.size(); ++i) {
        if (i) { o += client ? "," : ", "; }
        if (v.kind == '{') { o += std::string(keys[v.sub[i].first][client]) + (client ? ":" : ": "); }
        o += text(v.sub[i].second, client);
    }
    return o + (v.kind == '{' ? '}' : ']');
}

static void shuffle(val & v, std::mt19937 & g) {
    if (v.kind == '{') { std::shuffle(v.sub.begin(), v.sub.end(), g); }
    for (auto & s : v.sub) { shuffle(s.second, g); }
}

int main() {
    {
        memory m;
        m.note("c1", "edit", R"({"path": "a.c", "old": "x", "new": "y"})");
        check("flat",            m, "c1", "edit", R"({"new":"y","old":"x","path":"a.c"})", R"({"path":"a.c","old":"x","new":"y"})");
        check("same order",      m, "c1", "edit", R"({"path":"a.c","old":"x","new":"y"})", R"({"path":"a.c","old":"x","new":"y"})");
        check("blanks stay",     m, "c1", "edit", "\n{ \"new\" : \"y\",\n  \"old\":\"x\" ,\"path\": \"a.c\" }\n", "\n{ \"path\": \"a.c\",\n  \"old\":\"x\" ,\"new\" : \"y\" }\n");
        check("renamed id",      m, "zz", "edit", R"({"new":"y","old":"x","path":"a.c"})", R"({"path":"a.c","old":"x","new":"y"})");
        // not certain: left alone
        check("value changed",   m, "c1", "edit", R"({"new":"Y","old":"x","path":"a.c"})", R"({"new":"Y","old":"x","path":"a.c"})");
        check("values swapped",  m, "c1", "edit", R"({"new":"x","old":"y","path":"a.c"})", R"({"new":"x","old":"y","path":"a.c"})");
        check("argument added",  m, "c1", "edit", R"({"all":false,"new":"y","old":"x","path":"a.c"})", R"({"all":false,"new":"y","old":"x","path":"a.c"})");
        check("argument gone",   m, "c1", "edit", R"({"new":"y","old":"x"})", R"({"new":"y","old":"x"})");
        check("other function",  m, "c1", "move", R"({"new":"y","old":"x","path":"a.c"})", R"({"new":"y","old":"x","path":"a.c"})");
        check("key twice",       m, "c1", "edit", R"({"new":"y","new":"y","old":"x","path":"a.c"})", R"({"new":"y","new":"y","old":"x","path":"a.c"})");
        check("not strict JSON", m, "c1", "edit", R"({"new":"y","old":"x","path":"a.c",})", R"({"new":"y","old":"x","path":"a.c",})");
        check("cut off",         m, "c1", "edit", R"({"new":"y","old":"x","path":"a.)", R"({"new":"y","old":"x","path":"a.)");
        check("empty",           m, "c1", "edit", "", "");
    }
    {   // nested objects, and keys with the same name on several levels and in several list items
        memory m;
        m.note("n", "f", R"({"z": {"b": 1, "a": {"b": 2, "a": 3}}, "a": [{"b": 1, "a": 2}, {"a": 2, "b": 1}, [], {}], "b": 1})");
        check("nested", m, "n", "f", R"({"a":[{"a":2,"b":1},{"b":1,"a":2},[],{}],"b":1,"z":{"a":{"a":3,"b":2},"b":1}})",
                                     R"({"z":{"b":1,"a":{"b":2,"a":3}},"a":[{"b":1,"a":2},{"a":2,"b":1},[],{}],"b":1})");
        check("list order is a value", m, "n", "f", R"({"a":[{"a":2,"b":1},[],{"b":1,"a":2},{}],"b":1,"z":{"a":{"a":3,"b":2},"b":1}})",
                                                    R"({"a":[{"a":2,"b":1},[],{"b":1,"a":2},{}],"b":1,"z":{"a":{"a":3,"b":2},"b":1}})");
    }
    {   // numbers: another spelling of the same value counts as the same and is not rewritten; another value or type does not
        memory m;
        m.note("n", "f", R"({"y": 1.0, "x": 1e3, "big": 12345678901234567890, "s": "1"})");
        check("number spelling", m, "n", "f", R"({"big":12345678901234567890,"s":"1","x":1000,"y":1})", R"({"y":1,"x":1000,"big":12345678901234567890,"s":"1"})");
        check("big number off by one", m, "n", "f", R"({"big":12345678901234567891,"s":"1","x":1000,"y":1})", R"({"big":12345678901234567891,"s":"1","x":1000,"y":1})");
        check("string for number", m, "n", "f", R"({"big":12345678901234567890,"s":1,"x":1000,"y":1})", R"({"big":12345678901234567890,"s":1,"x":1000,"y":1})");
    }
    {   // escapes: the same text counts as the same, the client's spelling stays
        memory m;
        m.note("u", "f", "{\"\u0444\u0430\u0439\u043b\": \"\u6587\U0001F600\", \"a\": \"\\n\"}");
        check("unicode", m, "u", "f", "{\"a\":\"\\u000A\",\"\\u0444\u0430\u0439\u043b\":\"\\u6587\\ud83d\\ude00\"}", "{\"\\u0444\u0430\u0439\u043b\":\"\\u6587\\ud83d\\ude00\",\"a\":\"\\u000A\"}");
        check("lone surrogate", m, "u", "f", "{\"a\":\"\\n\",\"\u0444\u0430\u0439\u043b\":\"\\ud83d\"}", "{\"a\":\"\\n\",\"\u0444\u0430\u0439\u043b\":\"\\ud83d\"}");
    }
    {   // equal contents, two orders: the id decides; without a known id nothing is certain
        memory m;
        m.note("p", "f", R"({"a": 1, "b": 2, "c": 3})");
        m.note("q", "f", R"({"c": 3, "a": 1, "b": 2})");
        check("by id p", m, "p", "f", R"({"b":2,"a":1,"c":3})", R"({"a":1,"b":2,"c":3})");
        check("by id q", m, "q", "f", R"({"b":2,"a":1,"c":3})", R"({"c":3,"a":1,"b":2})");
        check("unknown id", m, "r", "f", R"({"b":2,"a":1,"c":3})", R"({"b":2,"a":1,"c":3})");
        m.note("p", "f", R"({"b": 2, "c": 3, "a": 1})"); // models that number their calls reuse an id
        check("id used twice", m, "p", "f", R"({"b":2,"a":1,"c":3})", R"({"b":2,"a":1,"c":3})");
    }
    {   // an order that belongs to another structure (two contents with one hash) is refused, never applied in part
        const std::string s = R"({"a":{"c":1,"b":2},"d":[{"f":1,"e":2}]})";
        for (const std::vector<uint32_t> & order : std::vector<std::vector<uint32_t>> { {}, { 0 }, { 0, 1, 1 }, { 0, 1, 1, 0, 2, 0 }, { 0, 0, 1, 0, 1, 0 }, { 5, 0, 1, 0, 1, 0 }, { 0, 1, 1, 0, 1, 0, 0, 1 } }) {
            server_tool_order::node root;
            size_t at = 0;
            if (server_tool_order::parser(s).object(root)) { server_tool_order::arrange(s, root, order, at); }
            if (at == order.size()) { printf("FAIL foreign order of %zu taken\n", order.size()); n_fail++; }
        }
    }
    {   // the oldest calls leave
        memory m(100);
        for (int i = 0; i < 1000; ++i) { m.note("i" + std::to_string(i), "f", "{\"b\": " + std::to_string(i) + ", \"a\": 0}"); }
        if (m.size() != 100) { printf("FAIL size %zu\n", m.size()); n_fail++; }
        check("kept", m, "i950", "f", R"({"a":0,"b":950})", R"({"b":950,"a":0})");
        check("left", m, "i10",  "f", R"({"a":0,"b":10})",  R"({"a":0,"b":10})");
    }
    // random calls: the client's spelling in random member order must come back as the client's spelling in the model's order
    std::mt19937 g(7);
    int n_moved = 0;
    for (int i = 0; i < 20000; ++i) {
        memory m;
        const val v = make(g, 0);
        val c = v;
        shuffle(c, g);
        m.note("r", "f", text(v, false));
        n_moved += text(c, true) != text(v, true);
        check("random", m, "r", "f", text(c, true), text(v, true));
        if (n_fail > 5) { break; }
    }
    printf("%s, %d of 20000 random calls were reordered\n", n_fail ? "FAILED" : "all argument order tests passed", n_moved);
    return n_fail ? 1 : 0;
}
