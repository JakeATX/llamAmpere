#pragma once

// Argument order of tool calls (on by default, LLAMA_SERVER_TOOL_ORDER=0 = calls go into the prompt as the client sent them).
//
// Some clients send a tool call back with its arguments in another order than the model wrote them. The prompt then
// differs from the tokens in the cache from the first moved argument on, and everything after it is read again.
// The server keeps the key order of every tool call it returned (positions only, no values) and puts the arguments of a
// returning call back into that order before the template runs.
//
// The order is applied only when the whole call is the same: function name, keys and values are compared through a
// 128-bit hash that does not depend on the order. A changed, added or missing argument, a key that occurs twice, text that is
// not strict JSON, or two calls with equal contents and different orders that the id cannot tell apart: the call stays as it
// was sent. Members are moved as pieces of the client's own text, so no value, number format or escape ever changes.

#include "ggml-defaults.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <locale>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace server_tool_order {

struct node {
    char   kind = 0;                // '{' '[' '"' '0' (number) 'l' (true, false, null)
    size_t beg = 0, end = 0;        // the value's span in the text
    std::string        str;         // decoded string
    std::vector<std::string> keys;  // decoded keys of an object, in text order
    std::vector<size_t>      key_beg;
    std::vector<node>        sub;   // values of an object or an array
    std::vector<uint32_t>    sorted; // positions of the members, by key
};

struct parser {
    const std::string & t;
    size_t p = 0;
    explicit parser(const std::string & text) : t(text) {}

    void ws() { while (p < t.size() && (t[p] == ' ' || t[p] == '\t' || t[p] == '\n' || t[p] == '\r')) { ++p; } }

    bool hex4(uint32_t & v) {
        if (t.size() - p < 4) { return false; }
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = t[p++];
            const int  d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (d < 0) { return false; }
            v = v * 16 + (uint32_t) d;
        }
        return true;
    }

    static void utf8(std::string & o, uint32_t c) {
        if (c < 0x80) { o += (char) c; return; }
        if (c < 0x800) { o += (char) (0xc0 | c >> 6); }
        else {
            if (c < 0x10000) { o += (char) (0xe0 | c >> 12); }
            else { o += (char) (0xf0 | c >> 18); o += (char) (0x80 | (c >> 12 & 0x3f)); }
            o += (char) (0x80 | (c >> 6 & 0x3f));
        }
        o += (char) (0x80 | (c & 0x3f));
    }

    bool string(std::string & o) {
        if (p >= t.size() || t[p] != '"') { return false; }
        for (++p; p < t.size();) {
            const unsigned char c = (unsigned char) t[p++];
            if (c == '"') { return true; }
            if (c < 0x20) { return false; }
            if (c != '\\') { o += (char) c; continue; }
            if (p >= t.size()) { return false; }
            switch (t[p++]) {
                case '"': o += '"'; break;   case '\\': o += '\\'; break; case '/': o += '/'; break;
                case 'b': o += '\b'; break;  case 'f': o += '\f'; break;  case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;  case 't': o += '\t'; break;
                case 'u': {
                    uint32_t a, b;
                    if (!hex4(a) || (a >= 0xdc00 && a < 0xe000)) { return false; }
                    if (a >= 0xd800 && a < 0xdc00) {
                        if (t.size() - p < 6 || t[p] != '\\' || t[p + 1] != 'u') { return false; }
                        p += 2;
                        if (!hex4(b) || b < 0xdc00 || b > 0xdfff) { return false; }
                        a = 0x10000 + ((a - 0xd800) << 10) + (b - 0xdc00);
                    }
                    utf8(o, a);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool number() {
        const auto digits = [&] { const size_t a = p; while (p < t.size() && t[p] >= '0' && t[p] <= '9') { ++p; } return p - a; };
        if (p < t.size() && t[p] == '-') { ++p; }
        const bool zero = p < t.size() && t[p] == '0';
        const size_t n = digits();
        if (n == 0 || (zero && n > 1)) { return false; }
        if (p < t.size() && t[p] == '.') { ++p; if (digits() == 0) { return false; } }
        if (p < t.size() && (t[p] == 'e' || t[p] == 'E')) {
            ++p;
            if (p < t.size() && (t[p] == '+' || t[p] == '-')) { ++p; }
            if (digits() == 0) { return false; }
        }
        return true;
    }

    bool value(node & n, int depth) {
        ws();
        if (p >= t.size() || depth > 64) { return false; }
        n.beg = p;
        const char c = t[p];
        if (c == '{' || c == '[') {
            n.kind = c;
            const char close = c == '{' ? '}' : ']';
            ++p;
            ws();
            if (p < t.size() && t[p] == close) { ++p; n.end = p; return true; }
            for (;;) {
                if (c == '{') {
                    ws();
                    n.key_beg.push_back(p);
                    n.keys.emplace_back();
                    if (!string(n.keys.back())) { return false; }
                    ws();
                    if (p >= t.size() || t[p++] != ':') { return false; }
                }
                n.sub.emplace_back();
                if (!value(n.sub.back(), depth + 1)) { return false; }
                ws();
                if (p >= t.size()) { return false; }
                if (t[p] == ',') { ++p; continue; }
                if (t[p] != close) { return false; }
                ++p;
                break;
            }
            if (c == '{') {
                n.sorted.resize(n.keys.size());
                for (size_t i = 0; i < n.sorted.size(); ++i) { n.sorted[i] = (uint32_t) i; }
                std::sort(n.sorted.begin(), n.sorted.end(), [&](uint32_t a, uint32_t b) { return n.keys[a] < n.keys[b]; });
                for (size_t i = 1; i < n.sorted.size(); ++i) {
                    if (n.keys[n.sorted[i - 1]] == n.keys[n.sorted[i]]) { return false; } // which one counts is not certain
                }
            }
        } else if (c == '"') {
            n.kind = '"';
            if (!string(n.str)) { return false; }
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            n.kind = '0';
            if (!number()) { return false; }
        } else {
            n.kind = 'l';
            for (const char * w : { "true", "false", "null" }) {
                const std::string s = w;
                if (t.compare(p, s.size(), s) == 0) { p += s.size(); n.end = p; return true; }
            }
            return false;
        }
        n.end = p;
        return true;
    }

    // the whole text is one object
    bool object(node & n) {
        if (!value(n, 0) || n.kind != '{') { return false; }
        ws();
        return p == t.size();
    }
};

// order-independent identity of a call
struct ident {
    uint64_t a = 14695981039346656037ull, b = 0x9e3779b97f4a7c15ull, n = 0;
    void add(const char * s, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            a = (a ^ (unsigned char) s[i]) * 1099511628211ull;
            b = (b + (unsigned char) s[i] + 1) * 0xd6e8feb86659fd93ull;
            b ^= b >> 32;
        }
        n += len;
    }
    void add(char tag, const std::string & s) { // the length goes in too, so neighbours cannot run into each other
        const std::string h = tag + std::to_string(s.size()) + ":";
        add(h.data(), h.size());
        add(s.data(), s.size());
    }
    bool operator==(const ident & o) const { return a == o.a && b == o.b && n == o.n; }
};

// one spelling for equal numbers: a client may write 1.0 as 1 or 1e3 as 1000
inline std::string number_key(const std::string & s) {
    if (s.find_first_of(".eE") == std::string::npos) {
        return s == "-0" ? "0" : s;
    }
    std::istringstream is(s);
    is.imbue(std::locale::classic());
    double d = 0.0;
    if (!(is >> d) || !std::isfinite(d)) {
        return s;
    }
    if (d == std::floor(d) && std::fabs(d) < 9007199254740992.0) {
        return std::to_string((long long) d);
    }
    char buf[40];
    snprintf(buf, sizeof(buf), "%.17g", d);
    return buf;
}

// hash the value and note, for every object in key order, where its members stand in the text
inline void walk(const std::string & t, const node & n, ident & h, std::vector<uint32_t> & order) {
    switch (n.kind) {
        case '{': {
            h.add('{', std::to_string(n.sub.size()));
            if (n.sub.size() > 1) { order.insert(order.end(), n.sorted.begin(), n.sorted.end()); }
            for (const uint32_t i : n.sorted) {
                h.add('k', n.keys[i]);
                walk(t, n.sub[i], h, order);
            }
        } break;
        case '[':
            h.add('[', std::to_string(n.sub.size()));
            for (const auto & s : n.sub) { walk(t, s, h, order); }
            break;
        case '"': h.add('"', n.str); break;
        case '0': h.add('0', number_key(t.substr(n.beg, n.end - n.beg))); break;
        default:  h.add('l', t.substr(n.beg, n.end - n.beg)); break;
    }
}

// the text with every object's members at the noted places; `at` walks through `order` as walk() wrote it. The text between
// two members (comma, blanks) stays where it is.
inline std::string arrange(const std::string & t, const node & n, const std::vector<uint32_t> & order, size_t & at) {
    if (n.kind != '{' && n.kind != '[') {
        return t.substr(n.beg, n.end - n.beg);
    }
    const size_t m = n.sub.size();
    std::vector<uint32_t> from(m); // place in the text -> member that goes there
    for (size_t i = 0; i < m; ++i) { from[i] = (uint32_t) i; }
    if (n.kind == '{' && m > 1) {
        // two different structures with one hash: the order does not belong to this text
        std::vector<bool> seen(m);
        bool ok = at <= order.size() && m <= order.size() - at;
        for (size_t k = 0; ok && k < m; ++k) {
            const uint32_t to = order[at + k];
            ok = to < m && !seen[to];
            if (ok) {
                seen[to] = true;
                from[to] = n.sorted[k];
            }
        }
        if (!ok) {
            at = SIZE_MAX;
            return "";
        }
        at += m;
    }
    std::vector<std::string> piece(m);
    for (size_t k = 0; k < m; ++k) {
        const size_t i = n.kind == '{' ? n.sorted[k] : k;
        const size_t b = n.kind == '{' ? n.key_beg[i] : n.sub[i].beg;
        piece[i] = t.substr(b, n.sub[i].beg - b) + arrange(t, n.sub[i], order, at);
    }
    std::string o;
    size_t pos = n.beg;
    for (size_t i = 0; i < m; ++i) {
        const size_t b = n.kind == '{' ? n.key_beg[i] : n.sub[i].beg;
        o += t.substr(pos, b - pos);
        o += piece[from[i]];
        pos = n.sub[i].end;
    }
    return o + t.substr(pos, n.end - pos);
}

inline bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_SERVER_TOOL_ORDER");
        return e && *e ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    return on;
}

class memory {
public:
    explicit memory(size_t max_calls = 16384) : cap(max_calls) {}

    // a finished call as the model wrote it
    void note(const std::string & id, const std::string & name, const std::string & args) {
        node root;
        rec  r;
        if (!read(name, args, root, r)) { return; }
        if (r.order.empty() || r.order.size() > 4096) { return; } // nothing to order, or absurdly large
        r.id = id;
        std::lock_guard<std::mutex> lock(mtx);
        const auto range = index.equal_range(r.h.a);
        for (auto it = range.first; it != range.second; ++it) {
            rec & o = *it->second;
            if (o.h == r.h && o.id == id) {
                o.clash = o.clash || o.order != r.order; // the same id and contents in two orders: never guess
                calls.splice(calls.end(), calls, it->second);
                return;
            }
        }
        calls.push_back(std::move(r));
        index.emplace(calls.back().h.a, std::prev(calls.end()));
        while (calls.size() > cap) {
            const auto old = index.equal_range(calls.front().h.a);
            for (auto it = old.first; it != old.second; ++it) {
                if (it->second == calls.begin()) { index.erase(it); break; }
            }
            calls.pop_front();
        }
    }

    // put `args` into the order the model wrote; false = left as it is
    bool restore(const std::string & id, const std::string & name, std::string & args) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (calls.empty()) { return false; }
        }
        node root;
        rec  r;
        if (!read(name, args, root, r) || r.order.empty()) { return false; }
        std::vector<uint32_t> order;
        {
            std::lock_guard<std::mutex> lock(mtx);
            const rec * by_id = nullptr;
            const rec * any   = nullptr;
            bool        clash = false;
            const auto  range = index.equal_range(r.h.a);
            for (auto it = range.first; it != range.second; ++it) {
                const rec & o = *it->second;
                if (!(o.h == r.h)) { continue; }
                if (!id.empty() && o.id == id) { by_id = &o; }
                clash = clash || o.clash || (any != nullptr && any->order != o.order);
                any   = &o;
            }
            const rec * use = by_id != nullptr ? (by_id->clash ? nullptr : by_id) : clash ? nullptr : any; // a client may rename ids
            if (use == nullptr || use->order == r.order || use->order.size() != r.order.size()) { return false; }
            order = use->order;
        }
        size_t at = 0;
        const std::string body = arrange(args, root, order, at);
        if (at != order.size()) { return false; }
        args = args.substr(0, root.beg) + body + args.substr(root.end);
        return true;
    }

    size_t size() {
        std::lock_guard<std::mutex> lock(mtx);
        return calls.size();
    }

private:
    struct rec {
        std::string           id;
        ident                 h;
        std::vector<uint32_t> order;
        bool                  clash = false;
    };

    static bool read(const std::string & name, const std::string & args, node & root, rec & r) {
        if (!parser(args).object(root)) { return false; }
        r.h.add('n', name);
        walk(args, root, r.h, r.order);
        return true;
    }

    size_t                                                      cap;
    std::mutex                                                  mtx;
    std::list<rec>                                              calls; // front = longest unused
    std::unordered_multimap<uint64_t, std::list<rec>::iterator> index;
};

inline memory & store() {
    static memory m;
    return m;
}

} // namespace server_tool_order
