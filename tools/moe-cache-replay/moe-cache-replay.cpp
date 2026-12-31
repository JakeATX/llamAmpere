// fork (EXPTRACE-REPLAY): llama-moe-cache-replay, offline expert-cache policy replay of MCT1 routing traces.
// See moe-cache-replay.h for what is the server's own code and what is modelled. CPU only, no model, no GPU.
//
//   llama-moe-cache-replay -t trace.bin [-t more.bin] --cache-mib 9000,11491,13000 [--policy classlru,arc]
//       [--prior counts.tsv --prior-keep 0.10,0.15 --prior-class 7 --prior-soft-mult 1,4] [--nextpf 0,8]
//       [-s scores.bin ... --prior-bonus 0,0.04,0.1 --protect-top 0,2]
//       [--cpu-share 0] [--max-batch 32] [--tail-slots 0] [--skip-tokens 1000] [--reset-per-file]
//       [--link gen4x8=12.5 --link gen4x16=21] [--copy-us 0] [--base-ms X | --calib-tps T --calib-link gen4x16]
//       [--expect-hits N --expect-misses M] [--json out.json]
// Every list option makes arms (the cross product); --calib-arm (default 1) is the calibration arm for --calib-tps.

#include "moe-cache-replay.h"

#include <cinttypes>
#include <cstdlib>
#include <string>
#include <vector>

struct link_bw {
    std::string name;
    double gbps; // effective host-to-device GB/s (1e9 bytes) for expert-sized copies
};

static std::vector<std::string> split_list(const std::string & s) {
    std::vector<std::string> out;
    size_t p = 0;
    while (p <= s.size()) {
        const size_t q = s.find(',', p);
        const std::string t = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        if (!t.empty()) {
            out.push_back(t);
        }
        if (q == std::string::npos) {
            break;
        }
        p = q + 1;
    }
    return out;
}

static bool parse_double(const std::string & s, double & v) {
    char * end = nullptr;
    v = strtod(s.c_str(), &end);
    return end && *end == '\0' && std::isfinite(v);
}

static bool parse_doubles(const std::string & s, std::vector<double> & out) {
    out.clear();
    for (const std::string & t : split_list(s)) {
        double v;
        if (!parse_double(t, v)) {
            return false;
        }
        out.push_back(v);
    }
    return !out.empty();
}

static void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s -t TRACE [-t TRACE ...] (--cache-mib L | --slots L | --frac L) [options]\n"
        "  replays MCT1/MCT2 traces (LLAMA_MOE_CACHE_TRACE=<file> on llama-server/llama-cli) through the server's expert-cache policy\n"
        "  L = comma list; every list option multiplies the arms\n"
        "  --cache-mib L        cache size in MiB as --moe-cache-mib (one device / tensor split budget rule)\n"
        "  --slots L            fixed slots per cache group (LLAMA_MOE_CACHE_SLOTS)\n"
        "  --frac L             slots = fraction of the group's experts (policy studies)\n"
        "  --policy L           classlru (default) and/or arc (LLAMA_MOE_CACHE_ARC=1)\n"
        "  --prior FILE         PFPRIOR counts file (LLAMA_MOE_CACHE_PRIOR: '<layer> <expert> <count>' lines)\n"
        "  --prior-keep L       LLAMA_MOE_CACHE_PRIOR_KEEP (default 0.25)\n"
        "  --prior-class N      LLAMA_MOE_CACHE_PRIOR_CLASS (1..7, default 7)\n"
        "  --prior-soft-mult L  LLAMA_MOE_CACHE_PRIOR_SOFT_MULT (needs a build with the soft-decay prior; 1 = hard floor)\n"
        "  --nextpf L           LLAMA_MOE_CACHE_NEXT_PREFETCH budget (0 = off)\n"
        "  -s, --scores FILE    score trace (LLAMA_MOE_CACHE_TRACE_SCORES) of the trace given in the same position\n"
        "  --prior-bonus L      LLAMA_MOE_CACHE_PRIOR_BONUS: decode router bonus for VRAM-resident experts (needs scores;\n"
        "                       first-order: later tokens keep their recorded routing)\n"
        "  --protect-top L      keep the top R unbiased picks (LLAMA_MOE_CACHE_PRIOR_PROTECT_TOP; needs scores)\n"
        "  --cpu-share F        --moe-cache-cpu-share (default 0)\n"
        "  --max-batch N        LLAMA_MOE_CACHE_MAX_BATCH (default 32)\n"
        "  --tail-slots N       slots per group reserved for ONEGRAPH/exact-PF tails (default 0; a trace run has none)\n"
        "  --skip-tokens N      do not count the first N decode tokens (warm-up)\n"
        "  --reset-per-file     start every trace file with an empty cache (default: one session)\n"
        "  --link NAME=GBPS     effective H2D bandwidth (default gen4x8=12.5 gen4x16=21.0)\n"
        "  --copy-us X          fixed cost per upload copy in microseconds (default 0)\n"
        "  --base-ms X          decode ms/token without expert uploads, for the tok/s estimate\n"
        "  --calib-tps T        measured decode tok/s of the calibration arm's live run: base = 1000/T - its upload ms\n"
        "  --calib-link NAME    the link of that run (default gen4x16)\n"
        "  --calib-arm N        the arm (1-based, as numbered in the table) the live run used (default 1)\n"
        "  --expect-hits N, --expect-misses M  first arm's ubatch<=8 counts must match (validation; exit 3 otherwise)\n"
        "  --json FILE          write the results as JSON\n", argv0);
}

int main(int argc, char ** argv) {
    std::vector<std::string> traces, score_files;
    std::vector<double> bonuses = { 0.0 }, protects = { 0.0 };
    std::vector<double> mibs, slots, fracs, keeps = { 0.25 }, softs = { 1.0 }, nextpfs = { 0.0 };
    std::vector<std::string> policies = { "classlru" };
    mct_config base;
    std::vector<link_bw> links;
    double copy_us = 0.0, base_ms = -1.0, calib_tps = -1.0;
    std::string calib_link = "gen4x16", json_path;
    int calib_arm = 1;
    long long expect_hits = -1, expect_misses = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        auto bad = [&](const std::string & v) {
            fprintf(stderr, "bad value for %s: '%s'\n", a.c_str(), v.c_str());
            exit(2);
        };
        double d;
        if (a == "-t" || a == "--trace") {
            traces.push_back(next());
        } else if (a == "--cache-mib") {
            const std::string v = next(); if (!parse_doubles(v, mibs)) { bad(v); }
        } else if (a == "--slots") {
            const std::string v = next(); if (!parse_doubles(v, slots)) { bad(v); }
        } else if (a == "--frac") {
            const std::string v = next(); if (!parse_doubles(v, fracs)) { bad(v); }
        } else if (a == "--policy") {
            policies = split_list(next());
            for (const std::string & p : policies) {
                if (p != "classlru" && p != "arc") { bad(p); }
            }
        } else if (a == "-s" || a == "--scores") {
            score_files.push_back(next());
        } else if (a == "--prior-bonus") {
            const std::string v = next(); if (!parse_doubles(v, bonuses)) { bad(v); }
            for (double b : bonuses) { if (b < 0.0) { bad(v); } }
        } else if (a == "--protect-top") {
            const std::string v = next(); if (!parse_doubles(v, protects)) { bad(v); }
            for (double r : protects) { if (r < 0 || r > 64 || r != std::floor(r)) { bad(v); } }
        } else if (a == "--prior") {
            base.prior_path = next();
        } else if (a == "--prior-keep") {
            const std::string v = next(); if (!parse_doubles(v, keeps)) { bad(v); }
            for (double k : keeps) { if (k < 0.0 || k > 1.0) { bad(v); } }
        } else if (a == "--prior-class") {
            const std::string v = next();
            if (!parse_double(v, d) || d < 1 || d > moe_cache_lru::n_class - 1 || d != std::floor(d)) { bad(v); }
            base.prior_class = (int) d;
        } else if (a == "--prior-soft-mult") {
            const std::string v = next(); if (!parse_doubles(v, softs)) { bad(v); }
            for (double s : softs) { if (s < 1.0 || s > 1024.0) { bad(v); } }
        } else if (a == "--nextpf") {
            const std::string v = next(); if (!parse_doubles(v, nextpfs)) { bad(v); }
            for (double k : nextpfs) { if (k < 0 || k > 64 || k != std::floor(k)) { bad(v); } }
        } else if (a == "--cpu-share") {
            const std::string v = next(); if (!parse_double(v, d) || d < 0.0 || d > 1.0) { bad(v); }
            base.cpu_share = (float) d;
        } else if (a == "--max-batch") {
            const std::string v = next(); if (!parse_double(v, d) || d < 1 || d > 65536) { bad(v); }
            base.max_batch = (int64_t) d;
        } else if (a == "--tail-slots") {
            const std::string v = next(); if (!parse_double(v, d) || d < 0 || d > 4096) { bad(v); }
            base.tail_slots = (int32_t) d;
        } else if (a == "--skip-tokens") {
            const std::string v = next(); if (!parse_double(v, d) || d < 0) { bad(v); }
            base.skip_tokens = (int64_t) d;
        } else if (a == "--reset-per-file") {
            base.reset_per_file = true;
        } else if (a == "--link") {
            const std::string v = next();
            const size_t eq = v.find('=');
            if (eq == std::string::npos || eq == 0 || !parse_double(v.substr(eq + 1), d) || d <= 0.0) { bad(v); }
            links.push_back({ v.substr(0, eq), d });
        } else if (a == "--copy-us") {
            const std::string v = next(); if (!parse_double(v, d) || d < 0.0) { bad(v); }
            copy_us = d;
        } else if (a == "--base-ms") {
            const std::string v = next(); if (!parse_double(v, d) || d < 0.0) { bad(v); }
            base_ms = d;
        } else if (a == "--calib-tps") {
            const std::string v = next(); if (!parse_double(v, d) || d <= 0.0) { bad(v); }
            calib_tps = d;
        } else if (a == "--calib-arm") {
            const std::string v = next();
            calib_arm = atoi(v.c_str());
            if (calib_arm < 1) { bad(v); }
        } else if (a == "--calib-link") {
            calib_link = next();
        } else if (a == "--expect-hits") {
            const std::string v = next(); if (!parse_double(v, d) || d < 0) { bad(v); }
            expect_hits = (long long) d;
        } else if (a == "--expect-misses") {
            const std::string v = next(); if (!parse_double(v, d) || d < 0) { bad(v); }
            expect_misses = (long long) d;
        } else if (a == "--json") {
            json_path = next();
        } else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage(argv[0]);
            return 2;
        }
    }
    if (traces.empty() || (mibs.empty() + slots.empty() + fracs.empty()) != 2) {
        usage(argv[0]);
        fprintf(stderr, "need at least one trace and exactly one of --cache-mib, --slots, --frac\n");
        return 2;
    }
    if (base_ms >= 0.0 && calib_tps > 0.0) {
        fprintf(stderr, "--base-ms and --calib-tps exclude each other\n");
        return 2;
    }
    if (links.empty()) {
        // Taichi RTX 3090s sit on PCIe Gen4 x8 (measured pinned H2D ~12.0-13.4 GB/s per card); HOME 3090 Ti on Gen4 x16
        // (nsys on the Nano copy path: 116 MB/token at ~21 GB/s for expert-sized copies). Override with --link.
        links = { { "gen4x8", 12.5 }, { "gen4x16", 21.0 } };
    }
    if (calib_tps > 0.0 && std::none_of(links.begin(), links.end(), [&](const link_bw & l) { return l.name == calib_link; })) {
        fprintf(stderr, "--calib-link %s is not one of the links\n", calib_link.c_str());
        return 2;
    }

    mct_trace tr;
    for (size_t i = 0; i < traces.size(); ++i) {
        std::string err;
        if (!mct_read(traces[i], tr, err, i > 0)) {
            fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }
    if (score_files.size() > traces.size()) {
        fprintf(stderr, "more score files than traces\n");
        return 2;
    }
    for (size_t i = 0; i < score_files.size(); ++i) {
        std::string err;
        if (!mct_read_scores(score_files[i], tr, i, err)) {
            fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }
    size_t n_cached_layers = 0;
    for (const mct_group & g : tr.groups) {
        n_cached_layers += g.layers.size();
    }
    printf("trace: %zu file(s), %u layers, %zu cached layers in %zu group(s), top-%u, %zu lookups",
            traces.size(), tr.n_layer, n_cached_layers, tr.groups.size(), tr.n_expert_used, tr.recs.size());
    for (size_t ig = 0; ig < tr.groups.size(); ++ig) {
        const mct_group & g = tr.groups[ig];
        printf("%s group %zu: device %u, %u experts x %zu layers, %.3f MiB/expert", ig ? ";" : ",", ig, g.device, g.n_expert,
                g.layers.size(), g.expert_bytes / 1048576.0);
    }
    printf("\n");

    // the arms
    std::vector<mct_config> arms;
    const std::vector<double> & sizes = !mibs.empty() ? mibs : !slots.empty() ? slots : fracs;
    const bool prior = !base.prior_path.empty();
    for (double sz : sizes)
    for (const std::string & pol : policies)
    for (double keep : prior ? keeps : std::vector<double>{ 0.25 })
    for (double soft : prior ? softs : std::vector<double>{ 1.0 })
    for (double pf : nextpfs)
    for (double bon : bonuses)
    for (double pt : protects) {
        mct_config c = base;
        c.prior_bonus = (float) bon;
        c.protect_top = (int32_t) pt;
        char name[256];
        std::string sz_s;
        if (!mibs.empty()) {
            c.cache_mib = sz;
            sz_s = "mib=" + std::to_string((long long) std::llround(sz));
        } else if (!slots.empty()) {
            c.slots = (int32_t) sz;
            sz_s = "slots=" + std::to_string((long long) sz);
        } else {
            c.frac = sz;
            snprintf(name, sizeof(name), "frac=%.3f", sz);
            sz_s = name;
        }
        c.arc = pol == "arc";
        c.prior_keep = keep;
        c.prior_soft_mult = (float) soft;
        c.nextpf = (int32_t) pf;
        snprintf(name, sizeof(name), "%s %s%s", sz_s.c_str(), pol.c_str(), c.nextpf > 0 ? (" nextpf=" + std::to_string(c.nextpf)).c_str() : "");
        c.name = name;
        if (prior) {
            snprintf(name, sizeof(name), " prior keep=%.3f class=%d soft=%.2f", keep, c.prior_class, soft);
            c.name += name;
        }
        if (c.prior_bonus > 0.0f || c.protect_top > 0) {
            snprintf(name, sizeof(name), " bonus=%.3f protect=%d", c.prior_bonus, c.protect_top);
            c.name += name;
        }
        arms.push_back(c);
    }

    std::vector<mct_result> results(arms.size());
    for (size_t i = 0; i < arms.size(); ++i) {
        mct_replayer rp(tr, arms[i]);
        std::string err;
        if (!rp.run(results[i], err)) {
            fprintf(stderr, "error (%s): %s\n", arms[i].name.c_str(), err.c_str());
            return 1;
        }
    }

    // time model: upload ms/token = bytes/token / link + copies/token * copy_us; est. decode ms = base + upload ms
    auto upload_ms = [&](const mct_result & r, const link_bw & l) {
        const double tok = std::max<double>(1.0, (double) r.tokens_small);
        return (double) r.small.bytes / tok / (l.gbps * 1e9) * 1e3 + (double) r.small.copies / tok * copy_us * 1e-3;
    };
    if (calib_tps > 0.0) {
        const link_bw & l = *std::find_if(links.begin(), links.end(), [&](const link_bw & x) { return x.name == calib_link; });
        if ((size_t) calib_arm > results.size()) {
            fprintf(stderr, "--calib-arm %d: there are %zu arms\n", calib_arm, results.size());
            return 2;
        }
        const mct_result & rc = results[(size_t) calib_arm - 1];
        base_ms = 1000.0 / calib_tps - upload_ms(rc, l);
        printf("calibration: arm %d (%s) measured %.2f tok/s on %s: base %.3f ms/token + %.3f ms/token uploads (estimate)\n",
                calib_arm, arms[(size_t) calib_arm - 1].name.c_str(), calib_tps, calib_link.c_str(), base_ms, upload_ms(rc, l));
        if (base_ms <= 0.0) {
            fprintf(stderr, "warning: the calibration gives a base <= 0: the link speed or the measured tok/s does not fit this trace\n");
        }
    }

    printf("\n%-4s %-60s %8s %8s %9s %8s %9s %9s %9s", "arm", "config", "slots", "floor", "dec tok", "hit %", "miss/tok", "MiB/tok", "copy/tok");
    for (const link_bw & l : links) {
        printf("  %12s", (l.name + " ms").c_str());
        if (base_ms >= 0.0) {
            printf(" %9s", "est t/s");
        }
    }
    printf("\n");
    for (size_t i = 0; i < results.size(); ++i) {
        const mct_result & r = results[i];
        const mct_stats & s = r.small;
        const double tok = std::max<double>(1.0, (double) r.tokens_small);
        const uint64_t n = s.hits + s.misses;
        int32_t nsl = 0, nfl = 0;
        for (size_t ig = 0; ig < r.n_slots.size(); ++ig) {
            nsl += r.n_slots[ig];
            nfl += r.prior_floor[ig];
        }
        printf("%-4zu %-60s %8d %8d %9" PRIu64 " %8.2f %9.2f %9.2f %9.2f", i + 1, r.name.c_str(), nsl, nfl, r.tokens_small,
                n ? 100.0 * s.hits / n : 0.0, s.misses / tok, s.bytes / tok / 1048576.0, s.copies / tok);
        for (const link_bw & l : links) {
            const double ms = upload_ms(r, l);
            printf("  %12.3f", ms);
            if (base_ms >= 0.0) {
                printf(" %9.2f", base_ms + ms > 0.0 ? 1000.0 / (base_ms + ms) : -1.0);
            }
        }
        printf("\n");
    }
    printf("\nper arm: ubatch <= 8 / > 8 counts as the server's exit summary (llama_moe_cache: ubatch <= 8: hits = .., misses = ..)\n");
    for (size_t i = 0; i < results.size(); ++i) {
        const mct_result & r = results[i];
        printf("arm %zu: ubatch <= 8: hits = %" PRIu64 ", misses = %" PRIu64 " (%" PRIu64 " on the CPU), uploaded = %.2f MiB | "
               "ubatch > 8: hits = %" PRIu64 ", misses = %" PRIu64 ", uploaded = %.2f MiB | bypassed lookups %" PRIu64,
                i + 1, r.small.hits, r.small.misses, r.small.cpu, r.small.bytes / 1048576.0,
                r.large.hits, r.large.misses, r.large.bytes / 1048576.0, r.bypassed);
        if (r.score_rows > 0) {
            printf(" | scores: top-k of the recorded scores = recorded ids in %" PRIu64 " of %" PRIu64 " rows", r.score_rows_match, r.score_rows);
        }
        if (r.bias_rows > 0) {
            printf(" | router bias changed %.3f%% of %" PRIu64 " decode routes (first order)", 100.0 * r.routes_changed / ((double) r.bias_rows * tr.n_expert_used),
                    r.bias_rows * tr.n_expert_used);
        }
        if (arms[i].nextpf > 0) {
            printf(" | NEXTPF %" PRIu64 " experts (%.2f MiB, overlapped), %" PRIu64 " used (whole run)", r.pf_experts, r.pf_bytes / 1048576.0, r.pf_used);
        }
        if (!r.warn.empty()) {
            printf(" | WARN %s", r.warn.c_str());
        }
        printf("\n");
    }
    printf("estimates: upload ms = decode (<= 8-row) bytes per decode token / link + copies x copy-us; serial uploads, no overlap "
           "with compute (the copy path waits for them). NEXTPF bytes are not in the upload ms.\n");

    if (!json_path.empty()) {
        // JSON string: quotes, backslashes and control characters escaped
        auto js = [](const std::string & x) {
            std::string o;
            for (unsigned char ch : x) {
                if (ch == '"' || ch == '\\') {
                    o += '\\';
                    o += (char) ch;
                } else if (ch < 0x20) {
                    char b[8];
                    snprintf(b, sizeof(b), "\\u%04x", ch);
                    o += b;
                } else {
                    o += (char) ch;
                }
            }
            return o;
        };
        FILE * f = fopen(json_path.c_str(), "w");
        if (!f) {
            fprintf(stderr, "cannot write %s\n", json_path.c_str());
            return 1;
        }
        fprintf(f, "{\"traces\": [");
        for (size_t i = 0; i < traces.size(); ++i) {
            fprintf(f, "%s\"%s\"", i ? ", " : "", js(traces[i]).c_str());
        }
        fprintf(f, "], \"base_ms\": %.6f, \"arms\": [\n", base_ms);
        for (size_t i = 0; i < results.size(); ++i) {
            const mct_result & r = results[i];
            const double tok = std::max<double>(1.0, (double) r.tokens_small);
            const uint64_t n = r.small.hits + r.small.misses;
            int32_t nsl = 0;
            for (int32_t x : r.n_slots) {
                nsl += x;
            }
            fprintf(f, "  {\"config\": \"%s\", \"slots\": %d, \"decode_tokens\": %" PRIu64 ", \"hits\": %" PRIu64 ", \"misses\": %" PRIu64
                    ", \"cpu\": %" PRIu64 ", \"hit_rate\": %.6f, \"mib_per_token\": %.6f, \"copies_per_token\": %.6f, "
                    "\"large_hits\": %" PRIu64 ", \"large_misses\": %" PRIu64 ", \"bypassed\": %" PRIu64 ", \"nextpf_experts\": %" PRIu64
                    ", \"nextpf_used\": %" PRIu64 ", \"score_rows\": %" PRIu64 ", \"score_rows_match\": %" PRIu64
                    ", \"bias_rows\": %" PRIu64 ", \"routes_changed\": %" PRIu64 ", \"links\": {",
                    js(r.name).c_str(), nsl, r.tokens_small, r.small.hits, r.small.misses, r.small.cpu, n ? (double) r.small.hits / n : 0.0,
                    r.small.bytes / tok / 1048576.0, r.small.copies / tok, r.large.hits, r.large.misses, r.bypassed, r.pf_experts, r.pf_used,
                    r.score_rows, r.score_rows_match, r.bias_rows, r.routes_changed);
            for (size_t k = 0; k < links.size(); ++k) {
                const double ms = upload_ms(r, links[k]);
                fprintf(f, "%s\"%s\": {\"gbps\": %.3f, \"upload_ms\": %.6f, \"est_tps\": %.4f}", k ? ", " : "", js(links[k].name).c_str(),
                        links[k].gbps, ms, base_ms >= 0.0 && base_ms + ms > 0.0 ? 1000.0 / (base_ms + ms) : -1.0);
            }
            fprintf(f, "}}%s\n", i + 1 < results.size() ? "," : "");
        }
        fprintf(f, "]}\n");
        fclose(f);
    }

    if (expect_hits >= 0 || expect_misses >= 0) {
        const mct_result & r = results[0];
        const bool ok = (expect_hits < 0 || (long long) r.small.hits == expect_hits) && (expect_misses < 0 || (long long) r.small.misses == expect_misses);
        printf("validation: arm 1 ubatch <= 8 hits %" PRIu64 " misses %" PRIu64 " vs expected %lld / %lld: %s\n", r.small.hits, r.small.misses,
                expect_hits, expect_misses, ok ? "MATCH" : "MISMATCH");
        if (!ok) {
            return 3;
        }
    }
    return 0;
}
