// llama-draft-vocab-miss: offline miss rate of an ordered draft-vocabulary shortlist on token streams. CPU only, no
// model: it replays the runtime's own hot-tail policy (llama_mtp_hot_vocab, src/llama-mtp-vocab.h) request by request.
//
//   llama-draft-vocab-miss --list ORDERED.txt [--sizes 16384,32768] [--hot 0,4096] [--window 64] [--bypass 0.12]
//                          [--carry] --stream PANEL=GENERATED[,PROMPT] [--stream ...]
//
// ORDERED.txt  llama-mtp-vocab-v1 list in rank order, best first. A size N is its first N ids; with a hot tail H the
//              first N - H are static and the last H are the hot slots, exactly as --spec-draft-vocab-hot reads a map.
// GENERATED    one request's reply. A LLAMA_SPEC_TOKLOG file ("R ..." lines: the committed ids are read, and the
//              drafted ids with their accept count), or any text holding the token ids (JSON array, one per line).
// PROMPT       optional token ids of that request's prompt, same loose format. The server repoints the hot slots at
//              the prompt's ids before the reply (reset mode, the default); --carry keeps the tail across requests
//              and folds each reply in afterwards (LLAMA_SPEC_VOCAB_HOT_CARRY-style serving).
//
// Per panel, size and tail: tokens, miss rate, distinct missed ids, the share of --window token windows whose miss
// share is above --bypass (the windows the non-English bypass would score on the full head), and for toklogs the
// share of ACCEPTED draft tokens outside the list (the acceptance a list of that shape cannot keep).

#include "llama-mtp-vocab.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

struct request {
    std::vector<int32_t> prompt;
    std::vector<int32_t> gen;      // committed reply tokens
    std::vector<int32_t> accepted; // toklog only: draft tokens the verify kept
};

struct tally {
    int64_t n = 0, miss = 0, n_win = 0, win_over = 0, n_acc = 0, acc_miss = 0, n_bad = 0;
    std::set<int32_t> missed;
};

// every integer of a text, in order (JSON array, CSV, one per line)
static std::vector<int32_t> scan_ints(const std::string & s) {
    std::vector<int32_t> out;
    const char * p = s.c_str();
    while (*p) {
        if ((*p >= '0' && *p <= '9') || (*p == '-' && p[1] >= '0' && p[1] <= '9')) {
            char * end = nullptr;
            out.push_back((int32_t) strtol(p, &end, 10));
            p = end;
        } else {
            ++p;
        }
    }
    return out;
}

// "R <slot> <task> <n_gen> <n_past> <t_us> <prev> <n_draft> <n_acc> <rescue> <path> | <d,q,..> ... | <committed ids>"
static bool parse_toklog_line(const std::string & line, request & r) {
    const size_t b0 = line.find('|');
    const size_t b1 = line.rfind('|');
    if (line.compare(0, 2, "R ") != 0 || b0 == std::string::npos || b1 == b0) {
        return false;
    }
    const std::vector<int32_t> head = scan_ints(line.substr(0, b0));
    if (head.size() < 8) {
        return false;
    }
    const int32_t n_acc = head[7];
    std::istringstream drafts(line.substr(b0 + 1, b1 - b0 - 1));
    std::string field;
    for (int32_t j = 0; drafts >> field; ++j) {
        if (j < n_acc) {
            r.accepted.push_back((int32_t) strtol(field.c_str(), nullptr, 10)); // the id is the first comma field
        }
    }
    for (const int32_t id : scan_ints(line.substr(b1 + 1))) {
        r.gen.push_back(id);
    }
    return true;
}

static bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static bool load_request(const std::string & gen_path, const std::string & prompt_path, request & r) {
    std::string text;
    if (!read_file(gen_path, text)) {
        fprintf(stderr, "cannot read %s\n", gen_path.c_str());
        return false;
    }
    if (text.compare(0, 2, "R ") == 0) {
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line)) {
            parse_toklog_line(line, r);
        }
    } else {
        r.gen = scan_ints(text);
    }
    if (!prompt_path.empty()) {
        if (!read_file(prompt_path, text)) {
            fprintf(stderr, "cannot read %s\n", prompt_path.c_str());
            return false;
        }
        r.prompt = scan_ints(text);
    }
    return true;
}

// one (size, hot) cell over the requests of a panel, in order
static tally score(const std::vector<int32_t> & ordered, int64_t n_vocab, int32_t size, int32_t hot,
        const std::vector<request> & reqs, bool carry, int32_t window, double bypass) {
    tally t;
    const std::vector<int32_t> ids(ordered.begin(), ordered.begin() + size);
    llama_mtp_hot_vocab hv;
    hv.init(ids, n_vocab, hot);
    std::vector<uint8_t> is_static(n_vocab, 0);
    for (int32_t i = 0; i < size - hot; ++i) {
        is_static[ids[i]] = 1;
    }
    auto covered = [&](int32_t id) { return is_static[id] || hv.slot_of[id] >= 0; };
    for (const request & r : reqs) {
        if (hot > 0) {
            if (!carry) {
                hv.reset();
            }
            hv.observe(r.prompt.data(), r.prompt.size());
            hv.select();
        }
        int32_t w_n = 0, w_miss = 0;
        for (const int32_t id : r.gen) {
            if (id < 0 || id >= n_vocab) {
                t.n_bad++;
                continue;
            }
            const bool miss = !covered(id);
            t.n++;
            t.miss += miss;
            if (miss) {
                t.missed.insert(id);
            }
            w_miss += miss;
            if (++w_n == window) {
                t.n_win++;
                t.win_over += (double) w_miss / window > bypass;
                w_n = w_miss = 0;
            }
        }
        for (const int32_t id : r.accepted) {
            if (id >= 0 && id < n_vocab) {
                t.n_acc++;
                t.acc_miss += !covered(id);
            }
        }
        if (hot > 0 && carry) {
            hv.observe(r.gen.data(), r.gen.size());
        }
    }
    return t;
}

static std::vector<int32_t> parse_list(const char * s) {
    return scan_ints(s);
}

static int selftest() {
    // ordered list 0..99 of a 1,000-token vocabulary; reply = 90 listed ids, 6 x id 500, 4 x id 600
    std::vector<int32_t> ordered;
    for (int32_t i = 0; i < 100; ++i) {
        ordered.push_back(i);
    }
    request r;
    for (int32_t i = 0; i < 90; ++i) {
        r.gen.push_back(i);
    }
    r.gen.insert(r.gen.end(), 6, 500);
    r.gen.insert(r.gen.end(), 4, 600);
    r.prompt = { 500, 500, 7 };
    r.accepted = { 1, 500, 600, 95 };
    int bad = 0;
    auto expect = [&](const char * what, int64_t got, int64_t want) {
        if (got != want) {
            fprintf(stderr, "selftest FAIL %s: got %lld want %lld\n", what, (long long) got, (long long) want);
            bad++;
        }
    };
    tally a = score(ordered, 1000, 100, 0, { r }, false, 50, 0.1);   // static 100: 500 and 600 miss
    expect("static miss", a.miss, 10);
    expect("static distinct", (int64_t) a.missed.size(), 2);
    expect("static windows", a.n_win, 2);
    expect("static windows over", a.win_over, 1);                    // the second 50 tokens hold all 10 misses
    expect("static accepted miss", a.acc_miss, 2);
    tally b = score(ordered, 1000, 100, 10, { r }, false, 50, 0.1);  // hot 10: the prompt puts 500 in a slot
    expect("hot miss", b.miss, 4);
    expect("hot accepted miss", b.acc_miss, 1);
    tally c = score(ordered, 1000, 50, 0, { r }, false, 50, 0.1);    // size 50: ids 50..89 miss too
    expect("size 50 miss", c.miss, 50);
    tally d = score(ordered, 1000, 100, 10, { r, r }, true, 50, 0.1); // carry: the second request has 600 from the first reply
    expect("carry miss", d.miss, 4);
    request tl;
    expect("toklog parse", parse_toklog_line("R 0 0 4 8 1 150087 3 2 -1 i | 153221,-1 149882,-1 151367,-1 | 153221 149882 150054", tl), 1);
    expect("toklog committed", (int64_t) tl.gen.size(), 3);
    expect("toklog accepted", (int64_t) tl.accepted.size(), 2);
    printf("draft-vocab-miss selftest: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

int main(int argc, char ** argv) {
    std::string list_path;
    std::vector<int32_t> sizes, hots = { 0 };
    std::vector<std::pair<std::string, request>> streams;
    int32_t window = 64;
    double bypass = 0.12;
    bool carry = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--selftest") {
            return selftest();
        } else if (a == "--list") {
            list_path = next();
        } else if (a == "--sizes") {
            sizes = parse_list(next());
        } else if (a == "--hot") {
            hots = parse_list(next());
        } else if (a == "--window") {
            window = std::max(1, atoi(next()));
        } else if (a == "--bypass") {
            bypass = atof(next());
        } else if (a == "--carry") {
            carry = true;
        } else if (a == "--stream") {
            const std::string v = next();
            const size_t eq = v.find('=');
            if (eq == std::string::npos) {
                fprintf(stderr, "--stream wants PANEL=GENERATED[,PROMPT]\n");
                return 2;
            }
            const std::string files = v.substr(eq + 1);
            const size_t comma = files.find(',');
            request r;
            if (!load_request(files.substr(0, comma), comma == std::string::npos ? "" : files.substr(comma + 1), r)) {
                return 2;
            }
            streams.emplace_back(v.substr(0, eq), std::move(r));
        } else {
            fprintf(stderr, "unknown argument %s (see the header of tools/draft-vocab-miss/draft-vocab-miss.cpp)\n", a.c_str());
            return 2;
        }
    }
    if (list_path.empty() || streams.empty()) {
        fprintf(stderr, "usage: %s --list ORDERED.txt [--sizes N,..] [--hot H,..] [--window 64] [--bypass 0.12] [--carry] "
                "--stream PANEL=GENERATED[,PROMPT] ...\n", argv[0]);
        return 2;
    }
    llama_mtp_vocab_map map;
    try {
        std::ifstream in(list_path);
        map = llama_mtp_vocab_read(in, (int64_t) 1 << 24);
    } catch (const std::exception & e) {
        fprintf(stderr, "%s: %s\n", list_path.c_str(), e.what());
        return 2;
    }
    if (sizes.empty()) {
        sizes = { (int32_t) map.ids.size() };
    }
    std::map<std::string, std::vector<request>> panels; // "ALL" pools every panel's requests in argument order
    for (const auto & s : streams) {
        panels[s.first].push_back(s.second);
        panels["ALL"].push_back(s.second);
    }
    if (panels.size() == 2) {
        panels.erase("ALL");
    }
    printf("list %s: %zu ordered ids of %lld, tail policy %s, window %d, bypass %.3f\n", list_path.c_str(), map.ids.size(),
            (long long) map.n_vocab, carry ? "carry" : "reset per request", window, bypass);
    printf("%-10s %7s %6s %9s %8s %8s %9s %10s %9s\n", "panel", "size", "hot", "tokens", "miss%", "distinct", "win>F%", "acc_draft", "acc_miss%");
    for (const auto & p : panels) {
        for (const int32_t size : sizes) {
            for (const int32_t hot : hots) {
                if (size <= 0 || size > (int32_t) map.ids.size() || hot < 0 || hot >= size) {
                    fprintf(stderr, "skip size %d hot %d: the list has %zu ids and hot must be below the size\n", size, hot, map.ids.size());
                    continue;
                }
                const tally t = score(map.ids, map.n_vocab, size, hot, p.second, carry, window, bypass);
                printf("%-10s %7d %6d %9lld %8.3f %8zu %9.2f %10lld %9.3f\n", p.first.c_str(), size, hot, (long long) t.n,
                        t.n ? 100.0*t.miss/t.n : 0.0, t.missed.size(), t.n_win ? 100.0*t.win_over/t.n_win : 0.0,
                        (long long) t.n_acc, t.n_acc ? 100.0*t.acc_miss/t.n_acc : 0.0);
                if (t.n_bad > 0) {
                    fprintf(stderr, "%s: %lld ids outside the vocabulary were skipped\n", p.first.c_str(), (long long) t.n_bad);
                }
            }
        }
    }
    return 0;
}
