// per-depth draft gates (common/speculative-dgate.h): LLAMA_SPEC_DGATE parser, presets, slot mapping, stop/drop
// replay semantics (mirrored by scripts/spec-dgate-tune.py --selftest) and the DGATE_LOG cap field
#include "speculative-dgate.h"
#include "test-portable-env.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static bool parse(const char * s, common_spec_dgate_config & c) {
    std::string err;
    const bool ok = common_spec_dgate_parse(s, c, err);
    CHECK(ok == err.empty());
    return ok;
}

int main() {
    common_spec_dgate_config c;

    // unset / off: valid, disabled, every slot ungated
    for (const char * s : { (const char *) nullptr, "", "0", "off", "  " }) {
        CHECK(parse(s, c));
        CHECK(!c.enabled && !c.invalid);
        for (int k = 0; k <= 16; ++k) {
            CHECK(c.threshold(k) == 0.0f);
        }
    }

    // preset g7 = s3..s5 0.25, s6..s7 0.3, kept mode; no gate on slot 1/2 or past 7
    CHECK(parse("g7", c));
    CHECK(c.enabled && c.mode == COMMON_SPEC_DGATE_MODE_KEPT);
    CHECK(c.threshold(1) == 0.0f && c.threshold(2) == 0.0f);
    CHECK(c.threshold(3) == 0.25f && c.threshold(4) == 0.25f && c.threshold(5) == 0.25f);
    CHECK(c.threshold(6) == 0.3f && c.threshold(7) == 0.3f);
    CHECK(c.threshold(8) == 0.0f && c.threshold(15) == 0.0f && c.threshold(16) == 0.0f);

    // explicit keys override the preset in order, mode switch
    CHECK(parse("g7, s3=0.1 ,mode=top1,s15=0.5", c));
    CHECK(c.enabled && c.mode == COMMON_SPEC_DGATE_MODE_TOP1);
    CHECK(c.threshold(3) == 0.1f && c.threshold(15) == 0.5f && c.threshold(4) == 0.25f);

    // malformed values: rejected, config left disabled
    for (const char * s : { "s1=0.2", "s16=0.2", "s2=1", "s2=1.5", "s2=-0.1", "s2=+0.1", "s2=0x1", "s2=abc",
                            "s2=0.2x", "mode=all", "mode=top1", "s2=0", "x=0.2", "g8", "s2=0.2,,s3=0.2", "s02=0.2",
                            "s2=", "=0.2", "s2=nan", "s2=inf" }) {
        std::string err;
        CHECK(!common_spec_dgate_parse(s, c, err));
        CHECK(!err.empty());
        CHECK(!c.enabled);
    }

    // g7 keeps its old meaning: no stop gates, no droplast
    CHECK(parse("g7", c));
    for (int k = 0; k <= 16; ++k) {
        CHECK(c.stop_threshold(k) == 0.0f);
    }
    CHECK(c.drop_last == 0.0f && c.threshold(7, true) == 0.3f && c.threshold(8, true) == 0.0f);

    // g7sd: stop after 2-4 < 0.25, drop 5 < 0.3, stop after 5-6 < 0.3, deepest < 0.4, top-1 product
    CHECK(parse("g7sd", c));
    CHECK(c.enabled && c.mode == COMMON_SPEC_DGATE_MODE_TOP1);
    CHECK(c.stop_threshold(1) == 0.0f);
    CHECK(c.stop_threshold(2) == 0.25f && c.stop_threshold(3) == 0.25f && c.stop_threshold(4) == 0.25f);
    CHECK(c.stop_threshold(5) == 0.3f && c.stop_threshold(6) == 0.3f && c.stop_threshold(7) == 0.0f);
    CHECK(c.threshold(5) == 0.3f && c.threshold(4) == 0.0f && c.threshold(6) == 0.0f);
    CHECK(c.threshold(4, true) == 0.4f && c.threshold(5, true) == 0.4f && c.threshold(1, true) == 0.0f);
    CHECK(c.threshold(16, true) == 0.0f && c.stop_threshold(15) == 0.0f && c.stop_threshold(-1) == 0.0f);

    // new keys and overrides after the preset
    CHECK(parse("g7sd,mode=kept,stop3=0.2,drop6=0.35,droplast=0.5,stop1=0.1,stop14=0.9", c));
    CHECK(c.mode == COMMON_SPEC_DGATE_MODE_KEPT);
    CHECK(c.stop_threshold(3) == 0.2f && c.threshold(6) == 0.35f && c.drop_last == 0.5f);
    CHECK(c.stop_threshold(1) == 0.1f && c.stop_threshold(14) == 0.9f);
    CHECK(c.threshold(6, true) == 0.5f && c.threshold(5, true) == 0.5f);
    CHECK(parse("stop2=0.3", c) && c.enabled && c.threshold(2) == 0.0f && c.stop_threshold(2) == 0.3f);
    CHECK(parse("droplast=0.4", c) && c.enabled && c.threshold(3) == 0.0f && c.threshold(3, true) == 0.4f);
    CHECK(parse("drop2=0.1", c) && c.threshold(2) == 0.1f);
    for (const char * s : { "stop0=0.2", "stop15=0.2", "drop1=0.2", "drop16=0.2", "stop=0.2", "drop=0.2",
                            "droplast=1", "droplast=-0.1", "stop2=0", "stop2=0.2x", "stop02=0.2", "droplast2=0.2",
                            "stopx=0.2", "g7sdx", "stop100=0.2" }) {
        std::string err;
        CHECK(!common_spec_dgate_parse(s, c, err));
        CHECK(!err.empty());
        CHECK(!c.enabled);
    }
    // a disabled config gates nothing
    {
        common_spec_dgate_config off;
        CHECK(off.threshold(3, true) == 0.0f && off.stop_threshold(3) == 0.0f);
    }

    // replay semantics; the same vectors are in scripts/spec-dgate-tune.py --selftest
    {
        const float qm[6] = { 0.9f, 0.5f, 0.9f, 0.9f, 0.9f, 0.9f };
        const float qk[6] = { 0.8f, 0.4f, 0.9f, 0.9f, 0.9f, 0.9f };
        int steps = 0;
        // off: everything kept
        CHECK(common_spec_dgate_replay_len(common_spec_dgate_config{}, 6, qm, qk, 6, &steps) == 6 && steps == 6);
        // top1 stop after 2: P(2) = 0.45 >= 0.25, P(3) = 0.405, P(4) = 0.3645 >= 0.3: no trip at 2..4;
        // drop 5: 0.3645 * 0.9 = 0.328 >= 0.3 keep; stop after 5: 0.328 >= 0.3 keep; slot 6 is the cap:
        // droplast 0.4 > 0.328 * 0.9 = 0.295: dropped -> 5 kept, 6 steps
        CHECK(parse("g7sd", c));
        CHECK(common_spec_dgate_replay_len(c, 6, qm, qk, 6, &steps) == 5 && steps == 6);
        // same round with cap 8 (drafting ended early for another reason): no droplast at 6, stop after 6 not
        // checked (last logged slot) -> 6 kept
        CHECK(common_spec_dgate_replay_len(c, 6, qm, qk, 8, &steps) == 6 && steps == 6);
        // kept mode: P(2) = 0.8 * 0.4 = 0.32, P(3) = 0.288, P(4) = 0.2592 >= 0.25; drop 5: 0.2592 * 0.9 = 0.233 < 0.3
        // -> 4 kept, 5 steps
        CHECK(parse("g7sd,mode=kept", c));
        CHECK(common_spec_dgate_replay_len(c, 6, qm, qk, 6, &steps) == 4 && steps == 5);
        // stop after 2 at 0.5 (kept: 0.32 < 0.5) -> 2 kept, 2 steps (slot 3 never drafted)
        CHECK(parse("mode=kept,stop2=0.5", c));
        CHECK(common_spec_dgate_replay_len(c, 6, qm, qk, 6, &steps) == 2 && steps == 2);
        // drop slot 2 at 0.5 (top-1: 0.9 * 0.5 = 0.45 < 0.5) -> 1 kept, 2 steps
        CHECK(parse("mode=top1,s2=0.5", c));
        CHECK(common_spec_dgate_replay_len(c, 6, qm, qk, 6, &steps) == 1 && steps == 2);
        // unknown probabilities never gate
        const float un[3] = { -1.0f, -1.0f, -1.0f };
        CHECK(parse("s2=0.9,stop1=0.9,droplast=0.9", c));
        CHECK(common_spec_dgate_replay_len(c, 3, un, un, 3, &steps) == 3 && steps == 3);
    }

    // DGATE_LOG line format: the optional trailing cap field
    {
        const std::string path = (std::filesystem::temp_directory_path() /
                ("test-spec-dgate-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                 ".log")).string();
        std::remove(path.c_str());
        {
            setenv("LLAMA_SPEC_DGATE_LOG", path.c_str(), 1);
            {
                common_spec_dgate_logger lg;
                lg.init(2);
                CHECK(lg.enabled);
                lg.set_pending(0, { { 0.5f, 0.25f }, { 1.0f, 1.0f } }, 7);
                lg.on_accept(0, 1, 2);
                lg.set_pending(1, { { 0.75f, 0.75f } });
                lg.on_accept(1, 1, 1);
                lg.set_pending(0, { { 0.5f, 0.5f } }, 3);
                lg.clear_pending(0);
                lg.set_pending(0, { { 0.5f, 0.5f } });
                lg.on_accept(0, 0, 1);
                lg.flush_all();
            }
            std::ifstream f(path);
            std::stringstream ss;
            ss << f.rdbuf();
            const std::string got = ss.str();
            const std::string want = "0 2 0.500000 0.250000 1.000000 1.000000 1 7\n"
                                     "2 1 0.500000 0.500000 0\n"
                                     "1 1 0.750000 0.750000 1\n";
            if (got != want) {
                std::fprintf(stderr, "log got:\n%s", got.c_str());
            }
            CHECK(got == want);
            std::remove(path.c_str());
        }
    }

    if (g_fail) {
        std::fprintf(stderr, "test-spec-dgate: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test-spec-dgate: OK\n");
    return 0;
}
