// the checks are assert()s: keep them in Release builds (CMake adds -DNDEBUG)
#ifdef NDEBUG
#undef NDEBUG
#endif

// Tests of the n-gram cache hot list (common_ngram_cache_load_file_hot / common_ngram_cache_cold):
// a hot list + cold store must behave exactly like the fully resident cache it was split from.

#include "ngram-cache.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>


namespace fs = std::filesystem;

static fs::path g_dir;

static std::string tmp_path(const std::string & name) {
    return (g_dir / name).string();
}

// token stream with structure: a sparse random Markov chain over a small vocab, so n-grams repeat with skewed
// continuation distributions (high- and low-utility entries both occur)
struct token_gen {
    std::mt19937 rng;
    int n_vocab;
    std::vector<std::vector<int>> next; // per token: a few likely successors

    token_gen(uint32_t seed, int n_vocab) : rng(seed), n_vocab(n_vocab) {
        next.resize(n_vocab);
        for (int t = 0; t < n_vocab; ++t) {
            const int k = 1 + (int) (rng() % 4);
            for (int i = 0; i < k; ++i) {
                next[t].push_back((int) (rng() % n_vocab));
            }
        }
    }

    std::vector<llama_token> gen(size_t n) {
        std::vector<llama_token> out;
        out.reserve(n);
        int t = (int) (rng() % n_vocab);
        for (size_t i = 0; i < n; ++i) {
            out.push_back(t);
            if (rng() % 10 == 0) {
                t = (int) (rng() % n_vocab);           // noise
            } else {
                const auto & nx = next[t];
                t = nx[(rng() % (nx.size()*nx.size())) / nx.size() == 0 ? 0 : rng() % nx.size()];
            }
        }
        return out;
    }
};

static double score_of(const common_ngram_cache_part & part) {
    int64_t mx = 0, sum = 0;
    for (const auto & tc : part) {
        mx = std::max<int64_t>(mx, tc.second);
        sum += tc.second;
    }
    return sum > 0 ? (double) mx * (double) mx / (double) sum : 0.0;
}

static common_ngram_cache materialize(const common_ngram_cache & hot, const common_ngram_cache_cold & cold) {
    common_ngram_cache all = hot;
    cold.materialize_into(all);
    return all;
}

static bool same_cache(const common_ngram_cache & a, const common_ngram_cache & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (const auto & item : a) {
        auto it = b.find(item.first);
        if (it == b.end() || it->second != item.second) {
            return false;
        }
    }
    return true;
}

static std::vector<char> read_bytes(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static void write_bytes(const std::string & path, const std::vector<char> & bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), bytes.size());
}

static const size_t HEADER_BYTES = 4 + 4 + 4 + 8 + 8 + 8 + 8;

static common_ngram_cache build_cache(uint32_t seed, size_t n_tokens, int n_vocab, int ngram_min, int ngram_max) {
    token_gen g(seed, n_vocab);
    std::vector<llama_token> toks = g.gen(n_tokens);
    common_ngram_cache c;
    common_ngram_cache_update(c, ngram_min, ngram_max, toks, (int) toks.size(), false);
    return c;
}

static const common_ngram_cache_vocab_id VOCAB = { 200, 0x1234567ULL };

// split + lookup equivalence for several hot fractions
static void test_split(const common_ngram_cache & full, const std::string & path) {
    for (double frac : { 0.1, 0.25, 0.5, 1.0 }) {
        common_ngram_cache      hot;
        common_ngram_cache_cold cold;
        std::string err;
        const auto st = common_ngram_cache_load_file_hot(path, hot, cold, frac, 0, VOCAB, err);
        assert(st == COMMON_NGRAM_CACHE_LOAD_OK);

        const size_t n_hot = (size_t) std::ceil(frac * (double) full.size());
        assert(hot.size() == n_hot);
        assert(cold.size() == full.size() - n_hot);

        // the hot list is the highest-utility part
        double min_hot = 1e30;
        for (const auto & item : hot) {
            auto it = full.find(item.first);
            assert(it != full.end());
            assert(it->second == item.second);
            min_hot = std::min(min_hot, score_of(item.second));
        }

        double max_cold = -1.0;
        size_t n_cold_found = 0;
        for (const auto & item : full) {
            if (hot.count(item.first)) {
                continue;
            }
            common_ngram_cache_part part;
            const bool found = cold.find(item.first, part);
            assert(found);
            assert(part == item.second);
            max_cold = std::max(max_cold, score_of(part));
            ++n_cold_found;
        }
        assert(n_cold_found == cold.size());
        if (cold.size() > 0) {
            assert(min_hot >= max_cold);
        }

        // absent n-grams are not found
        std::mt19937 rng(7);
        int n_absent = 0;
        for (int i = 0; i < 2000; ++i) {
            llama_token t[LLAMA_NGRAM_MAX];
            for (int j = 0; j < LLAMA_NGRAM_MAX; ++j) {
                t[j] = 1000 + (llama_token) (rng() % 100000); // outside the generator's vocab
            }
            common_ngram ng(t, 1 + (int) (rng() % LLAMA_NGRAM_MAX));
            common_ngram_cache_part part;
            assert(!cold.find(ng, part));
            ++n_absent;
        }
        assert(n_absent == 2000);

        // the whole split materializes back to the file's content
        assert(same_cache(materialize(hot, cold), full));

        // resident maps are smaller than the full cache's
        if (frac < 1.0) {
            assert(common_ngram_cache_mem_bytes(hot) < common_ngram_cache_mem_bytes(full));
        }
        assert(common_ngram_cache_mem_bytes(full) > full.size()*sizeof(common_ngram));

        printf("  split frac %.2f: %zu resident (~%.2f MiB) + %zu cold (%.2f MiB index), full ~%.2f MiB: OK\n",
               frac, hot.size(), common_ngram_cache_mem_bytes(hot)/1048576.0, cold.size(), cold.index_bytes()/1048576.0,
               common_ngram_cache_mem_bytes(full)/1048576.0);
    }
}

// drafts and updates through a hot list + cold store are identical to those of the fully resident caches
static void test_draft_update_equivalence(const std::string & path_dyn, const std::string & path_static) {
    std::string err;

    common_ngram_cache full_dyn, full_static;
    assert(common_ngram_cache_load_file(path_dyn,    full_dyn,    VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);
    assert(common_ngram_cache_load_file(path_static, full_static, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);

    common_ngram_cache      hot_dyn, hot_static;
    common_ngram_cache_cold cold_dyn, cold_static;
    assert(common_ngram_cache_load_file_hot(path_dyn,    hot_dyn,    cold_dyn,    0.2, 0, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);
    assert(common_ngram_cache_load_file_hot(path_static, hot_static, cold_static, 0.1, 0, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);
    const size_t n_hot0 = hot_dyn.size();

    token_gen g(1234, 200); // same chain family as the dynamic file (seed differs: partial overlap)
    token_gen g_file(11, 200);

    size_t n_drafts = 0, n_nonempty = 0, n_tokens = 0;
    for (int round = 0; round < 300; ++round) {
        // contexts from both a related and the file's own generator, so drafts hit the caches
        std::vector<llama_token> inp = (round % 2 ? g : g_file).gen(16 + round % 48);

        common_ngram_cache ctx_a, ctx_b;
        common_ngram_cache_update(ctx_a, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, inp, (int) inp.size(), false);
        common_ngram_cache_update(ctx_b, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, inp, (int) inp.size(), false);

        for (int n_draft = 1; n_draft <= 8; ++n_draft) {
            std::vector<llama_token> draft_a = { inp.back() };
            std::vector<llama_token> draft_b = { inp.back() };
            common_ngram_cache_draft(inp, draft_a, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, ctx_a, full_dyn, full_static);
            common_ngram_cache_draft(inp, draft_b, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, ctx_b, hot_dyn, hot_static,
                    &cold_dyn, &cold_static);
            assert(draft_a == draft_b);
            ++n_drafts;
            n_nonempty += draft_a.size() > 1;
            n_tokens   += draft_a.size() - 1;
        }

        // the dynamic cache learns from the sequence: counts of cold n-grams continue from the file's
        common_ngram_cache_update(full_dyn, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, inp, (int) inp.size(), false);
        common_ngram_cache_update(hot_dyn,  LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, inp, (int) inp.size(), false, 0, nullptr, nullptr, &cold_dyn);
    }
    assert(n_nonempty > n_drafts / 4); // the test has teeth: most rounds draft something
    assert(hot_dyn.size() > n_hot0);    // promotions happened
    assert(cold_dyn.n_hits > 0);
    assert(cold_static.n_hits > 0);

    assert(same_cache(materialize(hot_dyn, cold_dyn), full_dyn));
    assert(same_cache(materialize(hot_static, cold_static), full_static));

    printf("  drafts: %zu calls, %zu non-empty, %zu tokens identical; dynamic resident %zu -> %zu, "
           "cold lookups %llu/%llu promoted (dyn), %llu/%llu (static): OK\n",
           n_drafts, n_nonempty, n_tokens, n_hot0, hot_dyn.size(),
           (unsigned long long) cold_dyn.n_lookups, (unsigned long long) cold_dyn.n_hits,
           (unsigned long long) cold_static.n_lookups, (unsigned long long) cold_static.n_hits);

    // merge of a delta into hot + cold == merge into the full cache
    common_ngram_cache delta = build_cache(11, 3000, 200, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX);
    common_ngram_cache_merge(full_dyn, delta);
    common_ngram_cache_merge(hot_dyn, delta, 0, nullptr, &cold_dyn);
    assert(same_cache(materialize(hot_dyn, cold_dyn), full_dyn));
    printf("  merge into hot + cold: OK\n");
}

// n_max keeps the same utility multiset as common_ngram_cache_prune
static void test_n_max(const common_ngram_cache & full, const std::string & path) {
    const size_t n_max = full.size() / 3;

    common_ngram_cache pruned = full;
    common_ngram_cache_prune(pruned, n_max);
    assert(pruned.size() == n_max);

    common_ngram_cache      hot;
    common_ngram_cache_cold cold;
    std::string err;
    assert(common_ngram_cache_load_file_hot(path, hot, cold, 0.5, n_max, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);
    assert(hot.size() + cold.size() == n_max);
    assert(hot.size() == (size_t) std::ceil(0.5 * (double) n_max));

    common_ngram_cache kept = materialize(hot, cold);
    std::vector<double> sa, sb;
    for (const auto & item : pruned) {
        sa.push_back(score_of(item.second));
    }
    for (const auto & item : kept) {
        auto it = full.find(item.first);
        assert(it != full.end() && it->second == item.second);
        sb.push_back(score_of(item.second));
    }
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    assert(sa == sb);
    printf("  n_max %zu of %zu: same utilities as prune: OK\n", n_max, full.size());
}

// every malformed file gets the same status from the hot loader as from the stream loader
static void test_status_parity(const std::string & path_good) {
    const std::vector<char> good = read_bytes(path_good);
    assert(good.size() > HEADER_BYTES + 64);

    struct variant {
        const char * name;
        std::vector<char> bytes;
        common_ngram_cache_vocab_id vocab;
        common_ngram_cache_load_status expect;
    };
    std::vector<variant> vs;

    vs.push_back({ "good", good, VOCAB, COMMON_NGRAM_CACHE_LOAD_OK });
    vs.push_back({ "good, vocab unknown", good, common_ngram_cache_vocab_id{}, COMMON_NGRAM_CACHE_LOAD_OK });
    {
        auto b = good; b[HEADER_BYTES + 37] ^= 0x40;
        vs.push_back({ "flipped payload byte", b, VOCAB, COMMON_NGRAM_CACHE_LOAD_CORRUPT });
    }
    {
        auto b = good; b.resize(b.size() - 3);
        vs.push_back({ "truncated", b, VOCAB, COMMON_NGRAM_CACHE_LOAD_CORRUPT });
    }
    {
        auto b = good; b.push_back(0);
        vs.push_back({ "trailing byte", b, VOCAB, COMMON_NGRAM_CACHE_LOAD_CORRUPT });
    }
    {
        auto b = good; b.resize(10);
        vs.push_back({ "truncated header", b, VOCAB, COMMON_NGRAM_CACHE_LOAD_CORRUPT });
    }
    {
        auto b = good; b.resize(2);
        vs.push_back({ "2 bytes", b, VOCAB, COMMON_NGRAM_CACHE_LOAD_CORRUPT });
    }
    vs.push_back({ "empty", {}, VOCAB, COMMON_NGRAM_CACHE_LOAD_OK });
    vs.push_back({ "other vocab size", good, common_ngram_cache_vocab_id{ 300, VOCAB.hash }, COMMON_NGRAM_CACHE_LOAD_FOREIGN });
    vs.push_back({ "other vocab hash", good, common_ngram_cache_vocab_id{ VOCAB.n_tokens, 99 }, COMMON_NGRAM_CACHE_LOAD_FOREIGN });
    {
        auto b = good; b[4] = 3; // version 3
        vs.push_back({ "newer version", b, VOCAB, COMMON_NGRAM_CACHE_LOAD_FOREIGN });
    }
    {
        // header-less (older llama-lookup-create files): payload only
        std::vector<char> b(good.begin() + HEADER_BYTES, good.end());
        vs.push_back({ "header-less", b, VOCAB, COMMON_NGRAM_CACHE_LOAD_OK });
        auto t = b; t.resize(t.size() - 5);
        vs.push_back({ "header-less truncated", t, VOCAB, COMMON_NGRAM_CACHE_LOAD_CORRUPT });
    }
    {
        // a token outside the (known) vocab, with a correct checksum: rewrite the first continuation token
        common_ngram_cache c;
        std::string err;
        assert(common_ngram_cache_load_file(path_good, c, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);
        common_ngram_cache bad;
        bad[c.begin()->first] = { { 250, 3 } };
        const std::string p = tmp_path("bad_token.bin");
        assert(common_ngram_cache_save_file(bad, p, common_ngram_cache_vocab_id{}, err));
        vs.push_back({ "token outside vocab", read_bytes(p), VOCAB, COMMON_NGRAM_CACHE_LOAD_CORRUPT });
    }

    for (const auto & v : vs) {
        const std::string p = tmp_path("variant.bin");
        write_bytes(p, v.bytes);

        common_ngram_cache full;
        std::string err_a, err_b;
        const auto st_a = common_ngram_cache_load_file(p, full, v.vocab, err_a);

        common_ngram_cache      hot;
        common_ngram_cache_cold cold;
        const auto st_b = common_ngram_cache_load_file_hot(p, hot, cold, 0.3, 0, v.vocab, err_b);

        if (st_a != v.expect || st_b != v.expect) {
            fprintf(stderr, "variant '%s': expected %d, stream %d (%s), hot %d (%s)\n",
                    v.name, (int) v.expect, (int) st_a, err_a.c_str(), (int) st_b, err_b.c_str());
            assert(false);
        }
        if (st_b == COMMON_NGRAM_CACHE_LOAD_OK) {
            assert(same_cache(materialize(hot, cold), full));
        } else {
            assert(hot.empty() && cold.empty());
        }
        printf("  status '%s': %d: OK\n", v.name, (int) st_b);
    }

    // missing file
    {
        common_ngram_cache      hot;
        common_ngram_cache_cold cold;
        std::string err;
        assert(common_ngram_cache_load_file_hot(tmp_path("does_not_exist.bin"), hot, cold, 0.3, 0, VOCAB, err) ==
               COMMON_NGRAM_CACHE_LOAD_MISSING);
    }
    // invalid fractions are refused
    for (double f : { 0.0, -0.5, 1.5 }) {
        common_ngram_cache      hot;
        common_ngram_cache_cold cold;
        std::string err;
        assert(common_ngram_cache_load_file_hot(path_good, hot, cold, f, 0, VOCAB, err) != COMMON_NGRAM_CACHE_LOAD_OK);
        assert(hot.empty() && cold.empty());
    }
    printf("  missing file / invalid fractions: OK\n");
}

// duplicated n-grams: the last entry wins, as in the stream loader
static void test_duplicates() {
    // hand-built header-less payload: ngram (1,2) twice, (3) once
    std::vector<char> b;
    auto put = [&](int32_t v) { b.insert(b.end(), (char *) &v, (char *) &v + 4); };
    auto entry = [&](std::vector<int32_t> ng, std::vector<std::pair<int32_t, int32_t>> parts) {
        for (int i = 0; i < LLAMA_NGRAM_MAX; ++i) {
            put(i < (int) ng.size() ? ng[i] : LLAMA_TOKEN_NULL);
        }
        put((int32_t) parts.size());
        for (auto & p : parts) {
            put(p.first);
            put(p.second);
        }
    };
    entry({ 1, 2 }, { { 5, 1 }, { 6, 9 } });
    entry({ 3 },    { { 7, 2 } });
    entry({ 1, 2 }, { { 8, 4 } });
    const std::string p = tmp_path("dups.bin");
    write_bytes(p, b);

    common_ngram_cache full;
    std::string err;
    assert(common_ngram_cache_load_file(p, full, common_ngram_cache_vocab_id{}, err) == COMMON_NGRAM_CACHE_LOAD_OK);
    assert(full.size() == 2);

    for (double frac : { 0.5, 1.0 }) {
        common_ngram_cache      hot;
        common_ngram_cache_cold cold;
        assert(common_ngram_cache_load_file_hot(p, hot, cold, frac, 0, common_ngram_cache_vocab_id{}, err) == COMMON_NGRAM_CACHE_LOAD_OK);
        assert(hot.size() + cold.size() == 2);
        assert(same_cache(materialize(hot, cold), full));
    }
    printf("  duplicated n-grams: OK\n");
}

// sync_file recreating a missing file from a hot list writes the cold entries too; the mapping survives the file
// being replaced or removed; a moved cold store keeps working
static void test_sync_and_lifetime(const common_ngram_cache & full, const std::string & path_src) {
    const std::string p = tmp_path("sync.bin");
    fs::copy_file(path_src, p, fs::copy_options::overwrite_existing);

    common_ngram_cache      hot;
    common_ngram_cache_cold cold;
    std::string err;
    assert(common_ngram_cache_load_file_hot(p, hot, cold, 0.25, 0, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);

    // the file disappears; the mapping still answers
    fs::remove(p);
    {
        size_t n = 0;
        for (const auto & item : full) {
            if (hot.count(item.first)) {
                continue;
            }
            common_ngram_cache_part part;
            assert(cold.find(item.first, part) && part == item.second);
            if (++n == 500) {
                break;
            }
        }
    }

    // move
    common_ngram_cache_cold moved = std::move(cold);
    assert(cold.empty());
    assert(!moved.empty());
    assert(same_cache(materialize(hot, moved), full));

    // learn something, then sync: the file is missing, so it is recreated from hot + cold + nothing lost
    common_ngram_cache delta = build_cache(99, 2000, 200, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX);
    common_ngram_cache expect = full;
    common_ngram_cache_merge(expect, delta);
    common_ngram_cache_merge(hot, delta, 0, nullptr, &moved);

    bool from_disk = true;
    assert(common_ngram_cache_sync_file(p, hot, delta, 0, VOCAB, err, &from_disk, UINT64_MAX, UINT64_MAX, false, &moved));
    assert(!from_disk);
    assert(delta.empty());

    common_ngram_cache reread;
    assert(common_ngram_cache_load_file(p, reread, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);
    assert(same_cache(reread, expect));

    // without the cold store the same sync would lose the cold entries (the reason for the parameter)
    printf("  sync recreating the file from hot + cold (%zu n-grams), mapping after unlink, move: OK\n", reread.size());

    // clear() releases everything
    moved.clear();
    assert(moved.empty() && moved.index_bytes() == 0);
}

// the checkpoint cycle of the server: sync into an existing file (merge with disk), reload as hot list, keep
// learning through the new cold store, merge a later delta; the end state equals the fully resident cache's
static void test_checkpoint_cycle(const common_ngram_cache & full, const std::string & path_src) {
    const std::string p = tmp_path("ckpt.bin");
    fs::copy_file(path_src, p, fs::copy_options::overwrite_existing);
    std::string err;

    common_ngram_cache      hot;
    common_ngram_cache_cold cold;
    assert(common_ngram_cache_load_file_hot(p, hot, cold, 0.25, 0, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);
    common_ngram_cache ref = full;

    token_gen g(5, 200);
    for (int round = 0; round < 3; ++round) {
        std::vector<llama_token> inp = g.gen(4000);
        common_ngram_cache delta;
        common_ngram_cache_update(ref,   LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, inp, (int) inp.size(), false);
        common_ngram_cache_update(hot,   LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, inp, (int) inp.size(), false, 0, nullptr, nullptr, &cold);
        common_ngram_cache_update(delta, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, inp, (int) inp.size(), false);

        // worker: sync the delta into the existing file (the merge reads the file, so the resident map passed in
        // is replaced by the whole merged content), then reload it as hot + cold and swap that in
        common_ngram_cache ckpt = hot;
        bool from_disk = false;
        assert(common_ngram_cache_sync_file(p, ckpt, delta, 0, VOCAB, err, &from_disk, UINT64_MAX, UINT64_MAX, false, &cold));
        assert(from_disk);
        assert(same_cache(ckpt, ref));

        common_ngram_cache      hot2;
        common_ngram_cache_cold cold2;
        assert(common_ngram_cache_load_file_hot(p, hot2, cold2, 0.25, 0, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);
        assert(same_cache(materialize(hot2, cold2), ref));
        hot  = std::move(hot2);
        cold = std::move(cold2);
    }
    assert(same_cache(materialize(hot, cold), ref));
    printf("  checkpoint cycle (sync into the existing file, hot reload, x3): OK\n");
}

// a file rewritten in place while it is open gives misses, never a crash; a directory is refused
static void test_in_place_rewrite(const common_ngram_cache & full, const std::string & path_src) {
    std::string err;
#ifndef _WIN32
    const std::string p = tmp_path("inplace.bin");
    fs::copy_file(path_src, p, fs::copy_options::overwrite_existing);

    common_ngram_cache      hot;
    common_ngram_cache_cold cold;
    assert(common_ngram_cache_load_file_hot(p, hot, cold, 0.25, 0, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);

    // truncate the open file in place to its header
    {
        std::vector<char> b = read_bytes(p);
        b.resize(HEADER_BYTES);
        std::ofstream f(p, std::ios::binary | std::ios::in | std::ios::out);
        f.write(b.data(), b.size());
        f.close();
        fs::resize_file(p, HEADER_BYTES);
    }
    size_t n_found = 0, n_tried = 0;
    for (const auto & item : full) {
        if (hot.count(item.first)) {
            continue;
        }
        common_ngram_cache_part part;
        n_found += cold.find(item.first, part);
        if (++n_tried == 1000) {
            break;
        }
    }
    assert(n_tried > 0 && n_found == 0);
    common_ngram_cache all = hot;
    cold.materialize_into(all);
    assert(all.size() == hot.size());

    // overwrite in place with garbage of the original length: still no crash, never a wrong n-gram
    fs::copy_file(path_src, p, fs::copy_options::overwrite_existing);
    common_ngram_cache      hot2;
    common_ngram_cache_cold cold2;
    assert(common_ngram_cache_load_file_hot(p, hot2, cold2, 0.25, 0, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_OK);
    {
        std::vector<char> b = read_bytes(p);
        std::mt19937 rng(3);
        for (size_t i = HEADER_BYTES; i < b.size(); ++i) {
            b[i] = (char) (rng() & 0xff);
        }
        std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
        f.write(b.data(), b.size());
    }
    for (const auto & item : full) {
        if (hot2.count(item.first)) {
            continue;
        }
        common_ngram_cache_part part;
        if (cold2.find(item.first, part)) {
            assert(false && "random bytes matched an n-gram");
        }
    }
#else
    // Windows has no pread, so the cold store keeps an in-memory copy of the file
    (void) full;
    (void) path_src;
#endif

    // a directory is not a cache file
    common_ngram_cache      hot3;
    common_ngram_cache_cold cold3;
    assert(common_ngram_cache_load_file_hot(g_dir.string(), hot3, cold3, 0.25, 0, VOCAB, err) == COMMON_NGRAM_CACHE_LOAD_CORRUPT);
    printf("  in-place truncation / overwrite while open: misses, no crash; directory refused: OK\n");
}

static void test_load_quotas(const common_ngram_cache & full, const std::string & path) {
    uint64_t pairs = 0;
    for (const auto & item : full) {
        pairs += item.second.size();
    }
    std::string err;
    for (double frac : {0.1, 1.0}) {
        common_ngram_cache hot;
        common_ngram_cache_cold cold;
        assert(common_ngram_cache_load_file_hot(path, hot, cold, frac, 0, VOCAB, err, full.size(), pairs) == COMMON_NGRAM_CACHE_LOAD_OK);
        assert(same_cache(materialize(hot, cold), full));
        assert(common_ngram_cache_load_file_hot(path, hot, cold, frac, 0, VOCAB, err, full.size() - 1, pairs) == COMMON_NGRAM_CACHE_LOAD_LIMIT);
        assert(hot.empty() && cold.empty());
        assert(common_ngram_cache_load_file_hot(path, hot, cold, frac, 0, VOCAB, err, full.size(), pairs - 1) == COMMON_NGRAM_CACHE_LOAD_LIMIT);
        assert(hot.empty() && cold.empty());
        assert(common_ngram_cache_load_file_hot(path, hot, cold, frac, 1, VOCAB, err, 1, 1) == COMMON_NGRAM_CACHE_LOAD_LIMIT);
    }
    // Raw duplicates consume quotas even when they fold to one resident key and token.
    std::vector<char> duplicate;
    auto put = [&](int32_t value) { duplicate.insert(duplicate.end(), (char *) &value, (char *) &value + sizeof(value)); };
    for (int i = 0; i < 2; ++i) {
        put(1); put(2); put(LLAMA_TOKEN_NULL); put(LLAMA_TOKEN_NULL);
        put(2); put(3); put(1); put(3); put(2);
    }
    const auto legacy = tmp_path("quota-duplicates.bin");
    write_bytes(legacy, duplicate);
    common_ngram_cache hot;
    common_ngram_cache_cold cold;
    assert(common_ngram_cache_load_file_hot(legacy, hot, cold, 0.5, 0, VOCAB, err, 2, 4) == COMMON_NGRAM_CACHE_LOAD_OK);
    assert(hot.size() == 1);
    assert(common_ngram_cache_load_file_hot(legacy, hot, cold, 0.5, 0, VOCAB, err, 1, 4) == COMMON_NGRAM_CACHE_LOAD_LIMIT);
    assert(common_ngram_cache_load_file_hot(legacy, hot, cold, 0.5, 0, VOCAB, err, 2, 3) == COMMON_NGRAM_CACHE_LOAD_LIMIT);
    assert(hot.empty() && cold.empty());
    // Reject a large sparse file before making an input buffer for it.
    const auto oversized = tmp_path("quota-oversized.bin");
    write_bytes(oversized, {});
    fs::resize_file(oversized, 1024 * 1024);
    assert(common_ngram_cache_load_file_hot(oversized, hot, cold, 0.1, 0, VOCAB, err, 1, 1) == COMMON_NGRAM_CACHE_LOAD_LIMIT);
    assert(hot.empty() && cold.empty());
    printf("  hot loader quotas: entries, pairs, duplicates, pruning and input bytes: OK\n");
}

static void test_promoted_quota() {
    const auto path = tmp_path("promoted-quota.bin");
    const llama_token a[] = {1, 2}, b[] = {3, 4}, c[] = {5};
    common_ngram_cache full;
    full[common_ngram(a, 2)][7] = 100;
    full[common_ngram(b, 2)][8] = 90;
    std::string err;
    assert(common_ngram_cache_save_file(full, path, VOCAB, err));
    for (bool merge : {false, true}) {
        common_ngram_cache hot, context, dynamic;
        common_ngram_cache_cold cold;
        assert(common_ngram_cache_load_file_hot(path, hot, cold, 0.5, 0, VOCAB, err, 3, 2) == COMMON_NGRAM_CACHE_LOAD_OK);
        common_ngram_cache_limits limits(hot, 3, 2);
        assert(hot.size() == 1 && limits.continuations_left == 1);
        std::vector<llama_token> inp = {3, 4}, draft = {4};
        common_ngram_cache_draft(inp, draft, 1, 1, 2, context, dynamic, hot, nullptr, &cold);
        assert(hot.size() == 2 && cold.n_hits == 1);
        if (merge) {
            common_ngram_cache extra;
            extra[common_ngram(c, 1)][6] = 1;
            extra[common_ngram(a, 2)][9] = 1;
            common_ngram_cache_merge(hot, extra, 0, &limits, &cold);
        } else {
            inp = {5, 6};
            common_ngram_cache_update(hot, 1, 1, inp, 1, false, 0, nullptr, &limits, &cold);
        }
        assert(limits.continuations_left == 0);
        assert(same_cache(hot, full));
    }
    printf("  draft promotions count toward update and merge quotas: OK\n");
}

static void test_bounded_missing_sync() {
    const llama_token a[] = {1}, b[] = {2}, c[] = {3};
    std::string err;
    for (bool reverse : {false, true}) {
        const auto path = tmp_path(reverse ? "bounded-sync-b.bin" : "bounded-sync-a.bin");
        common_ngram_cache full;
        full[common_ngram(a, 1)][7] = 100;
        full[common_ngram(b, 1)][8] = reverse ? 90 : 1;
        full[common_ngram(c, 1)][9] = reverse ? 1 : 90;
        assert(common_ngram_cache_save_file(full, path, VOCAB, err));
        common_ngram_cache hot, delta;
        common_ngram_cache_cold cold;
        assert(common_ngram_cache_load_file_hot(path, hot, cold, 0.25, 0, VOCAB, err, 3, 3) == COMMON_NGRAM_CACHE_LOAD_OK);
        assert(hot.size() == 1 && cold.size() == 2);
        fs::remove(path);
        bool from_disk = true;
        assert(common_ngram_cache_sync_file(path, hot, delta, 2, VOCAB, err, &from_disk, 3, 3, false, &cold));
        assert(!from_disk && delta.empty());
        common_ngram_cache_prune(full, 2);
        assert(same_cache(hot, full));
        common_ngram_cache reread;
        assert(common_ngram_cache_load_file(path, reread, VOCAB, err, 3, 3) == COMMON_NGRAM_CACHE_LOAD_OK);
        assert(same_cache(reread, full));
        assert(cold.empty());
        common_ngram_cache_limits limits(hot, 3, 3);
        std::vector<llama_token> inp = {1, 10};
        common_ngram_cache_update(hot, 1, 1, inp, 1, false, 2, nullptr, &limits, &cold);
        assert(limits.continuations_left == 0);
        const llama_token evicted = reverse ? 3 : 2;
        inp = {60, evicted};
        std::vector<llama_token> draft = {evicted};
        common_ngram_cache context, stat;
        common_ngram_cache_draft(inp, draft, 1, 1, 1, context, hot, stat, &cold);
        assert(hot.count(common_ngram(&evicted, 1)) == 0);
        size_t pairs = 0;
        for (const auto & entry : hot) {
            pairs += entry.second.size();
        }
        assert(hot.size() == 2 && pairs == 3);
    }
    printf("  bounded missing-file sync ranks all cold entries before pruning: OK\n");
}

static void test_bounded_edit_retires_cold() {
    const auto path = tmp_path("bounded-edit.bin");
    const llama_token a[] = {1}, b[] = {2}, c[] = {3};
    common_ngram_cache full;
    full[common_ngram(a, 1)][7] = 100;
    full[common_ngram(b, 1)][8] = 90;
    full[common_ngram(c, 1)][9] = 80;
    std::string err;
    assert(common_ngram_cache_save_file(full, path, VOCAB, err));
    for (bool merge : {false, true}) {
        common_ngram_cache hot;
        common_ngram_cache_cold cold;
        assert(common_ngram_cache_load_file_hot(path, hot, cold, 0.25, 0, VOCAB, err, 3, 3) == COMMON_NGRAM_CACHE_LOAD_OK);
        common_ngram_cache_limits limits(hot, 3, 3);
        if (merge) {
            common_ngram_cache extra;
            extra[common_ngram(a, 1)][10] = 1;
            common_ngram_cache_merge(hot, extra, 2, &limits, &cold);
        } else {
            std::vector<llama_token> inp = {1, 10};
            common_ngram_cache_update(hot, 1, 1, inp, 1, false, 2, nullptr, &limits, &cold);
        }
        assert(cold.empty() && limits.continuations_left == 0);
        assert(same_cache(hot, full));
        common_ngram_cache context, stat;
        std::vector<llama_token> inp = {60, 3}, draft = {3};
        common_ngram_cache_draft(inp, draft, 1, 1, 1, context, hot, stat, &cold);
        assert(same_cache(hot, full));
    }
    printf("  bounded edits retire cold entries before learning and later drafting: OK\n");
}

int main(void) {
    g_dir = fs::temp_directory_path() / ("test-ngram-cache-hot-" + std::to_string((long long) std::random_device{}()));
    fs::create_directories(g_dir);

    // dynamic-style cache (n-grams 1..4) and a static-style one (2-grams), from the same chain family
    const common_ngram_cache full_dyn    = build_cache(11, 60000, 200, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX);
    const common_ngram_cache full_static = build_cache(11, 200000, 200, LLAMA_NGRAM_STATIC, LLAMA_NGRAM_STATIC);

    const std::string path_dyn    = tmp_path("dyn.bin");
    const std::string path_static = tmp_path("static.bin");
    std::string err;
    assert(common_ngram_cache_save_file(full_dyn,    path_dyn,    VOCAB, err));
    assert(common_ngram_cache_save_file(full_static, path_static, VOCAB, err));
    printf("test-ngram-cache-hot: dynamic %zu n-grams, static %zu n-grams\n", full_dyn.size(), full_static.size());

    test_split(full_dyn, path_dyn);
    test_draft_update_equivalence(path_dyn, path_static);
    test_n_max(full_dyn, path_dyn);
    test_status_parity(path_dyn);
    test_duplicates();
    test_load_quotas(full_dyn, path_dyn);
    test_promoted_quota();
    test_bounded_missing_sync();
    test_bounded_edit_retires_cold();
    test_sync_and_lifetime(full_dyn, path_dyn);
    test_checkpoint_cycle(full_dyn, path_dyn);
    test_in_place_rewrite(full_dyn, path_dyn);

    std::error_code ec;
    fs::remove_all(g_dir, ec);

    printf("test-ngram-cache-hot: all tests OK\n");
    return 0;
}
