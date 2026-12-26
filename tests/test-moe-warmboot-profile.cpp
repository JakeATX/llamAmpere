// Unit tests for persistent hot-expert warm-boot residency profile (llama-moe-warmboot-profile.{h,cpp}).
// Covers:
//   1. Model + tensor content fingerprint stability & strict mismatch rejection
//   2. Atomic save/reload roundtrip (including split-bucket variable layer_n_expert) & 80/20 session decay
//   3. Short-session protection guard & periodic save cadence
//   4. LLAMA_ARG_NO_CACHE_DISK=1 benchmark isolation, explicit CLI/env paths, read-only & conflict gates
//   5. Corrupt/truncated/bit-flipped/NaN/unwritable-path resilience
//   6. Realistic Zipfian pre-population hit-rate simulation on both ClassLRU and ARC moe_cache_lru

#include "llama-moe-warmboot-profile.h"
#include "llama-moe-cache-lru.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
#  include <process.h>
#else
#  include <unistd.h>
#endif

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

static void set_env_var(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val != nullptr) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

struct temp_dir_guard {
    std::filesystem::path dir;

    explicit temp_dir_guard(const char * tag) {
#if defined(_WIN32)
        const unsigned long long pid = (unsigned long long) _getpid();
#else
        const unsigned long long pid = (unsigned long long) getpid();
#endif
        static unsigned long long seq = 0;
        dir = std::filesystem::temp_directory_path() /
              ("llama-wbp-test-" + std::string(tag) + "-" + std::to_string(pid) + "-" + std::to_string(++seq));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }

    ~temp_dir_guard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

static llama_moe_warmboot_identity make_identity(
        uint32_t arch_id,
        uint32_t n_model_layers,
        const std::vector<uint32_t> & layer_ne,
        uint32_t n_expert_total,
        uint64_t model_bytes,
        const std::vector<uint8_t> & weight_sample) {
    llama_moe_warmboot_identity id;
    id.arch_id        = arch_id;
    id.n_model_layers = n_model_layers;
    id.n_cache_layers = (uint32_t) layer_ne.size();
    id.n_expert_total = n_expert_total;
    id.layer_n_expert = layer_ne;

    llama_moe_warmboot_fingerprint_builder fp;
    fp.add_model_meta(id.arch_id, "test-arch", id.n_model_layers, id.n_cache_layers,
            id.n_expert_total, 10u, 7u, model_bytes);
    for (uint32_t cil = 0; cil < id.n_cache_layers; ++cil) {
        if (layer_ne[cil] == 0) {
            continue;
        }
        const int64_t ne[4] = { 768, 4096, (int64_t) layer_ne[cil], 1 };
        const std::string tname = "blk." + std::to_string(cil) + ".ffn_up_exps.weight";
        fp.add_tensor_desc((int32_t) cil, tname.c_str(), 12, ne, 4096ull * 768ull,
                (uint64_t) layer_ne[cil] * 4096ull * 768ull,
                weight_sample.empty() ? nullptr : weight_sample.data(),
                weight_sample.size());
    }
    id.fingerprint = fp.finish();
    return id;
}

static void test_fingerprint_and_mismatch_rejection() {
    temp_dir_guard tmp("fp");
    const std::string path = (tmp.dir / "profile.bin").string();

    std::vector<uint8_t> weights_a(16384, 0x3cu);
    std::vector<uint8_t> weights_b = weights_a;
    weights_b[8192] ^= 0x01u; // single-bit weight difference at midpoint of >4KiB sampled tensor
    std::vector<uint8_t> weights_c = weights_a;
    weights_c.back() ^= 0x80u; // single-bit weight difference at tail of sampled tensor

    const auto id_a         = make_identity(10, 4, { 8, 8, 4, 4 }, 12, 42000000000ull, weights_a);
    const auto id_a_copy    = make_identity(10, 4, { 8, 8, 4, 4 }, 12, 42000000000ull, weights_a);
    const auto id_diff_w    = make_identity(10, 4, { 8, 8, 4, 4 }, 12, 42000000000ull, weights_b);
    const auto id_diff_tail = make_identity(10, 4, { 8, 8, 4, 4 }, 12, 42000000000ull, weights_c);
    const auto id_diff_arch = make_identity(11, 4, { 8, 8, 4, 4 }, 12, 42000000000ull, weights_a);
    const auto id_diff_sz   = make_identity(10, 4, { 8, 8, 4, 4 }, 12, 42000000001ull, weights_a);
    const auto id_diff_bkt  = make_identity(10, 4, { 6, 10, 4, 4 }, 12, 42000000000ull, weights_a);

    CHECK(id_a.valid());
    CHECK(id_a.fingerprint == id_a_copy.fingerprint);
    CHECK(id_a.fingerprint != id_diff_w.fingerprint);
    CHECK(id_a.fingerprint != id_diff_tail.fingerprint);
    CHECK(id_a.fingerprint != id_diff_arch.fingerprint);
    CHECK(id_a.fingerprint != id_diff_sz.fingerprint);
    CHECK(id_a.fingerprint != id_diff_bkt.fingerprint);

    llama_moe_warmboot_config cfg;
    cfg.enabled         = true;
    cfg.path            = path;
    cfg.min_rows_cold   = 1;
    cfg.min_rows_update = 1;

    llama_moe_warmboot_profile writer;
    CHECK(writer.init(id_a, cfg));
    const int32_t ids0[] = { 1, 2, 1, 3 };
    writer.observe(0, ids0, 4, 2);
    CHECK(writer.save());

    // Exact match loads cleanly.
    llama_moe_warmboot_profile ok_reader;
    CHECK(ok_reader.init(id_a_copy, cfg));
    CHECK(ok_reader.load());
    CHECK(ok_reader.loaded());

    // Every mismatch is strictly rejected.
    for (const auto & bad_id : { id_diff_w, id_diff_tail, id_diff_arch, id_diff_sz, id_diff_bkt }) {
        llama_moe_warmboot_profile bad_reader;
        CHECK(bad_reader.init(bad_id, cfg));
        CHECK(!bad_reader.load());
        CHECK(!bad_reader.loaded());
    }
}

static void test_atomic_roundtrip_decay_and_guard() {
    temp_dir_guard tmp("roundtrip");
    const std::string path = (tmp.dir / "sub" / "wbp.bin").string();

    // Split-bucket style: layer 0 has 6 experts, layer 1 uncached (0), layer 2 has 4 experts.
    std::vector<uint8_t> weights(2048, 0x5au);
    const auto id = make_identity(42, 3, { 6, 0, 4 }, 10, 123456789ull, weights);

    llama_moe_warmboot_config cfg;
    cfg.enabled         = true;
    cfg.path            = path;
    cfg.session_alpha   = 0.80;
    cfg.min_rows_cold   = 4;
    cfg.min_rows_update = 16;
    cfg.save_interval_s = 0;

    // Session 1 (cold): observe 4 rows on layer 0 and 4 rows on layer 2.
    llama_moe_warmboot_profile p1;
    CHECK(p1.init(id, cfg));
    CHECK(!p1.load()); // missing file

    // 2 rows (< min_rows_cold=4) should not save without force.
    const int32_t l0_ids[] = { 0, 2,  0, 3 };
    p1.observe(0, l0_ids, 4, 2);
    CHECK(!p1.save());
    CHECK(!std::filesystem::exists(path));

    // Add 2 more rows on layer 0 -> hits: e0=4/4 (1.0), e2=2/4 (0.5), e3=2/4 (0.5).
    p1.observe(0, l0_ids, 4, 2);
    // Layer 2: 4 rows -> e1=4/4 (1.0), e3=2/4 (0.5).
    const int32_t l2_ids[] = { 1, 3,  1, 3,  1, 0,  1, 0 };
    p1.observe(2, l2_ids, 8, 4);
    CHECK(p1.save());

    // Verify exact compact file size and no leftover .tmp files in parent dir.
    const size_t expected_size = 64u + 4u * 3u + 4u * (6u + 0u + 4u);
    CHECK(std::filesystem::exists(path));
    CHECK(std::filesystem::file_size(path) == expected_size);
    int tmp_leftovers = 0;
    for (const auto & ent : std::filesystem::directory_iterator(std::filesystem::path(path).parent_path())) {
        if (ent.path().filename().string().find(".tmp.") != std::string::npos) {
            ++tmp_leftovers;
        }
    }
    CHECK(tmp_leftovers == 0);

    // Session 2: reload, verify scores, test short-session guard, then full 80/20 blended save.
    llama_moe_warmboot_profile p2;
    CHECK(p2.init(id, cfg));
    CHECK(p2.load());
    CHECK(p2.loaded_sessions() == 1);
    CHECK(p2.loaded_total_rows() == 8);
    CHECK(std::fabs(p2.loaded_score(0, 0) - 1.0f) < 1e-6f);
    CHECK(std::fabs(p2.loaded_score(0, 2) - 0.5f) < 1e-6f);
    CHECK(std::fabs(p2.loaded_score(1, 0) - 0.0f) < 1e-6f);
    CHECK(std::fabs(p2.loaded_score(2, 1) - 1.0f) < 1e-6f);

    // Short session (4 rows < min_rows_update=16): must NOT overwrite existing disk profile.
    const int32_t shift_ids[] = { 5, 4,  5, 4,  5, 4,  5, 4 };
    p2.observe(0, shift_ids, 8, 4);
    CHECK(!p2.save());

    // Add 12 more rows (total 16 >= min_rows_update) on layer 0 only; layer 2 untouched.
    for (int i = 0; i < 3; ++i) {
        p2.observe(0, shift_ids, 8, 4);
    }
    CHECK(p2.maybe_save());

    // Reload Session 3: verify 80% new / 20% prior on layer 0, 100% preserved prior on untouched layer 2.
    llama_moe_warmboot_profile p3;
    CHECK(p3.init(id, cfg));
    CHECK(p3.load());
    CHECK(p3.loaded_sessions() == 2);
    CHECK(std::fabs(p3.loaded_score(0, 0) - 0.20f) < 1e-5f); // 0.80 * 0.0 + 0.20 * 1.0
    CHECK(std::fabs(p3.loaded_score(0, 2) - 0.10f) < 1e-5f); // 0.80 * 0.0 + 0.20 * 0.5
    CHECK(std::fabs(p3.loaded_score(0, 5) - 0.80f) < 1e-5f); // 0.80 * 1.0 + 0.20 * 0.0
    CHECK(std::fabs(p3.loaded_score(2, 1) - 1.00f) < 1e-5f); // untouched layer keeps prior
    CHECK(std::fabs(p3.loaded_score(2, 3) - 0.50f) < 1e-5f);
}

static void test_no_cache_disk_isolation_and_env_resolution() {
    temp_dir_guard tmp("env");
    const std::string cache_root = (tmp.dir / "cache").string();
    const std::string explicit_p = (tmp.dir / "explicit.bin").string();
    const uint64_t fp = UINT64_C(0x0123456789abcdef);

    set_env_var("LLAMA_CACHE", cache_root.c_str());
    set_env_var("LLAMA_MOE_WARMBOOT_PROFILE", nullptr);
    set_env_var("LLAMA_MOE_WARMBOOT_READONLY", nullptr);
    set_env_var("LLAMA_MOE_WARMBOOT_ALPHA", nullptr);
    set_env_var("LLAMA_MOE_WARMBOOT_MIN_ROWS", nullptr);
    set_env_var("LLAMA_MOE_WARMBOOT_SAVE_S", nullptr);

    // 1. Default auto mode (NO_CACHE_DISK unset) -> enabled with fingerprint-keyed path under LLAMA_CACHE.
    set_env_var("LLAMA_ARG_NO_CACHE_DISK", nullptr);
    {
        const auto cfg = llama_moe_warmboot_config::resolve_from_env(fp, /*has_conflict=*/false, /*det=*/false);
        CHECK(cfg.enabled);
        CHECK(!cfg.explicit_path);
        CHECK(cfg.path.find("wbp-0123456789abcdef.bin") != std::string::npos);
    }

    // 2. Benchmark hygiene: LLAMA_ARG_NO_CACHE_DISK=1 disables auto warm-boot completely!
    set_env_var("LLAMA_ARG_NO_CACHE_DISK", "1");
    {
        const auto cfg = llama_moe_warmboot_config::resolve_from_env(fp, /*has_conflict=*/false, /*det=*/false);
        CHECK(!cfg.enabled);
        CHECK(cfg.path.empty());
    }

    // 3. Explicit profile path still works even when LLAMA_ARG_NO_CACHE_DISK=1 is set.
    set_env_var("LLAMA_MOE_WARMBOOT_PROFILE", explicit_p.c_str());
    {
        const auto cfg = llama_moe_warmboot_config::resolve_from_env(fp, /*has_conflict=*/false, /*det=*/false);
        CHECK(cfg.enabled);
        CHECK(cfg.explicit_path);
        CHECK(cfg.path == explicit_p);
    }

    // 4. Explicit "off" disables even when LLAMA_ARG_NO_CACHE_DISK is unset.
    set_env_var("LLAMA_ARG_NO_CACHE_DISK", nullptr);
    set_env_var("LLAMA_MOE_WARMBOOT_PROFILE", "off");
    {
        const auto cfg = llama_moe_warmboot_config::resolve_from_env(fp, /*has_conflict=*/false, /*det=*/false);
        CHECK(!cfg.enabled);
    }

    // 5. Conflict or deterministic mode (with unset env) disables cleanly.
    set_env_var("LLAMA_MOE_WARMBOOT_PROFILE", nullptr);
    {
        CHECK(!llama_moe_warmboot_config::resolve_from_env(fp, /*has_conflict=*/true,  /*det=*/false).enabled);
        CHECK(!llama_moe_warmboot_config::resolve_from_env(fp, /*has_conflict=*/false, /*det=*/true ).enabled);
    }

    // 6. Read-only mode loads an existing profile but refuses to save.
    set_env_var("LLAMA_MOE_WARMBOOT_PROFILE", explicit_p.c_str());
    set_env_var("LLAMA_MOE_WARMBOOT_READONLY", "1");
    set_env_var("LLAMA_MOE_WARMBOOT_MIN_ROWS", "1");
    {
        std::vector<uint8_t> weights(512, 0x11u);
        const auto id = make_identity(3, 1, { 4 }, 4, 9999ull, weights);

        llama_moe_warmboot_config wcfg;
        wcfg.enabled = true;
        wcfg.path = explicit_p;
        wcfg.min_rows_cold = 1;
        llama_moe_warmboot_profile writer;
        CHECK(writer.init(id, wcfg));
        const int32_t ids[] = { 0, 1 };
        writer.observe(0, ids, 2, 1);
        CHECK(writer.save());

        const auto ro_cfg = llama_moe_warmboot_config::resolve_from_env(id.fingerprint, false, false);
        CHECK(ro_cfg.enabled && ro_cfg.read_only);
        llama_moe_warmboot_profile reader;
        CHECK(reader.init(id, ro_cfg));
        CHECK(reader.load());
        const int32_t ids2[] = { 2, 3 };
        reader.observe(0, ids2, 2, 10);
        CHECK(!reader.save(/*force=*/true)); // read-only never writes
    }

    // Clean up env vars.
    set_env_var("LLAMA_CACHE", nullptr);
    set_env_var("LLAMA_ARG_NO_CACHE_DISK", nullptr);
    set_env_var("LLAMA_MOE_WARMBOOT_PROFILE", nullptr);
    set_env_var("LLAMA_MOE_WARMBOOT_READONLY", nullptr);
    set_env_var("LLAMA_MOE_WARMBOOT_MIN_ROWS", nullptr);
}

static void test_corrupt_and_unwritable_resilience() {
    temp_dir_guard tmp("corrupt");
    const std::string path = (tmp.dir / "good.bin").string();

    std::vector<uint8_t> weights(512, 0x77u);
    const auto id = make_identity(5, 2, { 4, 4 }, 4, 55555ull, weights);

    llama_moe_warmboot_config cfg;
    cfg.enabled         = true;
    cfg.path            = path;
    cfg.min_rows_cold   = 1;
    cfg.min_rows_update = 1;

    llama_moe_warmboot_profile writer;
    CHECK(writer.init(id, cfg));
    const int32_t ids[] = { 0, 1, 2, 3 };
    writer.observe(0, ids, 4, 2);
    writer.observe(1, ids, 4, 2);
    CHECK(writer.save());

    // Read raw good bytes for controlled corruption tests.
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> good((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    CHECK(good.size() == 64u + 4u * 2u + 4u * 8u);

    auto try_load_bytes = [&](const std::vector<uint8_t> & buf, const char * name) {
        const std::string p = (tmp.dir / name).string();
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize) buf.size());
        out.close();
        llama_moe_warmboot_config c = cfg;
        c.path = p;
        llama_moe_warmboot_profile reader;
        CHECK(reader.init(id, c));
        return reader.load();
    };

    // 1. Empty / truncated header / truncated payload / trailing byte.
    CHECK(!try_load_bytes({}, "empty.bin"));
    CHECK(!try_load_bytes(std::vector<uint8_t>(good.begin(), good.begin() + 32), "trunc_hdr.bin"));
    CHECK(!try_load_bytes(std::vector<uint8_t>(good.begin(), good.end() - 4), "trunc_pay.bin"));
    {
        auto trailing = good;
        trailing.push_back(0x00);
        CHECK(!try_load_bytes(trailing, "trailing.bin"));
    }

    // 2. Single bit flip in payload caught by checksum.
    {
        auto flipped = good;
        flipped.back() ^= 0x01u;
        CHECK(!try_load_bytes(flipped, "bitflip_pay.bin"));
    }

    // 3. Single bit flip in header caught by checksum/magic.
    {
        auto flipped = good;
        flipped[40] ^= 0x80u;
        CHECK(!try_load_bytes(flipped, "bitflip_hdr.bin"));
    }

    // 4. NaN score with recomputed valid checksum still rejected.
    {
        auto nan_buf = good;
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(nan_buf.data() + 64u + 8u, &nan_val, sizeof(float));
        uint64_t chk = UINT64_C(0xcbf29ce484222325);
        for (size_t i = 0; i < 56; ++i) {
            chk = (chk ^ nan_buf[i]) * UINT64_C(0x100000001b3);
        }
        for (size_t i = 64; i < nan_buf.size(); ++i) {
            chk = (chk ^ nan_buf[i]) * UINT64_C(0x100000001b3);
        }
        for (int i = 0; i < 8; ++i) {
            nan_buf[56 + i] = (uint8_t) ((chk >> (8 * i)) & 0xffu);
        }
        CHECK(!try_load_bytes(nan_buf, "nan_score.bin"));
    }

    // 5. Unwritable target path (parent is a regular file) fails cleanly without crashing.
    {
        const std::string blocking_file = (tmp.dir / "not_a_dir").string();
        std::ofstream bf(blocking_file, std::ios::binary);
        bf << "x";
        bf.close();
        llama_moe_warmboot_config bad_cfg = cfg;
        bad_cfg.path = blocking_file + "/profile.bin";
        llama_moe_warmboot_profile p;
        CHECK(p.init(id, bad_cfg));
        p.observe(0, ids, 4, 2);
        CHECK(!p.save());
    }
}

static void run_hit_rate_simulation(bool use_arc) {
    temp_dir_guard tmp(use_arc ? "sim_arc" : "sim_lru");
    const std::string path = (tmp.dir / "nano_sim.bin").string();

    // Realistic scaled Mistral 5 Nano geometry: 8 MoE layers, 512 experts/layer, K=10 active/token,
    // ~44.7% VRAM residency (229 slots/layer -> 1,832 total slots in shared group).
    constexpr int32_t n_layers = 8;
    constexpr int32_t n_expert = 512;
    constexpr int32_t n_used   = 10;
    constexpr int32_t n_slots  = n_layers * 229;

    std::vector<uint32_t> layer_ne((size_t) n_layers, (uint32_t) n_expert);
    std::vector<uint8_t> weights(1024, 0x22u);
    const auto id = make_identity(99, (uint32_t) n_layers, layer_ne, (uint32_t) n_expert, 44775000000ull, weights);

    // Build per-layer Zipfian routing distributions (exponent 1.15, shifted hot permutation per layer).
    std::vector<std::vector<int32_t>> perm(n_layers, std::vector<int32_t>(n_expert));
    std::vector<double> cdf(n_expert, 0.0);
    {
        double sum = 0.0;
        for (int32_t r = 0; r < n_expert; ++r) {
            sum += 1.0 / std::pow((double) (r + 1), 1.15);
            cdf[r] = sum;
        }
        for (int32_t r = 0; r < n_expert; ++r) {
            cdf[r] /= sum;
        }
        std::mt19937 prng(1337u);
        for (int32_t il = 0; il < n_layers; ++il) {
            std::iota(perm[il].begin(), perm[il].end(), 0);
            std::shuffle(perm[il].begin(), perm[il].end(), prng);
        }
    }

    auto sample_route = [&](int32_t il, std::mt19937 & rng, std::vector<int32_t> & out) {
        out.clear();
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        while ((int32_t) out.size() < n_used) {
            const double u = u01(rng);
            const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
            const int32_t rank = (int32_t) std::min<size_t>((size_t) (it - cdf.begin()), (size_t) n_expert - 1);
            const int32_t e = perm[il][rank];
            if (std::find(out.begin(), out.end(), e) == out.end()) {
                out.push_back(e);
            }
        }
    };

    llama_moe_warmboot_config cfg;
    cfg.enabled         = true;
    cfg.path            = path;
    cfg.min_rows_cold   = 32;
    cfg.min_rows_update = 256;

    // Session 1: train profile over 1,000 decode tokens and persist atomically.
    {
        llama_moe_warmboot_profile sess1;
        CHECK(sess1.init(id, cfg));
        std::mt19937 rng(2026u);
        std::vector<int32_t> ids;
        for (int tok = 0; tok < 1000; ++tok) {
            for (int32_t il = 0; il < n_layers; ++il) {
                sample_route(il, rng, ids);
                sess1.observe(il, ids.data(), ids.size(), 1);
            }
        }
        CHECK(sess1.save());
    }

    // Generate a fresh unseen 128-token first turn for fair cold vs warm comparison.
    std::vector<std::vector<int32_t>> turn_routes((size_t) 128 * (size_t) n_layers);
    {
        std::mt19937 rng(9001u);
        for (int tok = 0; tok < 128; ++tok) {
            for (int32_t il = 0; il < n_layers; ++il) {
                sample_route(il, rng, turn_routes[(size_t) tok * (size_t) n_layers + (size_t) il]);
            }
        }
    }

    struct sim_result {
        double hit_32_pct  = 0.0;
        double hit_128_pct = 0.0;
    };

    auto eval_turn = [&](bool warm_start) -> sim_result {
        moe_cache_lru lru;
        lru.init(n_layers, n_expert, n_slots);
        if (use_arc) {
            lru.set_arc(true);
        }
        std::vector<std::vector<int32_t>> slot_maps(n_layers, std::vector<int32_t>(n_expert, lru.empty));
        for (int32_t il = 0; il < n_layers; ++il) {
            lru.slot_map[il] = slot_maps[il].data();
        }

        if (warm_start) {
            llama_moe_warmboot_profile prof;
            CHECK(prof.init(id, cfg));
            CHECK(prof.load());
            std::vector<int32_t> glayers(n_layers);
            std::iota(glayers.begin(), glayers.end(), 0);
            for (int32_t il : glayers) {
                for (int32_t e = 0; e < n_expert; ++e) {
                    const float sc = prof.loaded_score(il, e);
                    if (sc > 0.0f) {
                        const int32_t key = lru.make_key(il, e);
                        lru.crf[key]      = llama_moe_warmboot_profile::score_to_initial_crf(sc, moe_cache_lru::crf_half_life);
                        lru.last_use[key] = -1;
                    }
                }
            }
            const auto ranked = prof.select_group_top_k(glayers, n_slots);
            CHECK((int32_t) ranked.size() == n_slots);
            std::vector<int32_t> keep;
            keep.reserve(ranked.size());
            for (const auto & ent : ranked) {
                keep.push_back(lru.make_key(ent.layer, ent.expert));
            }
            std::sort(keep.begin(), keep.end());
            for (size_t s = 0; s < keep.size(); ++s) {
                const int32_t key = keep[s];
                lru.key_of[s] = key;
                lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] = (int32_t) s;
            }
            for (size_t i = ranked.size(); i-- > 0; ) {
                const int32_t key  = lru.make_key(ranked[i].layer, ranked[i].expert);
                const int32_t slot = lru.slot_map[ranked[i].layer][ranked[i].expert];
                if (lru.arc_enabled) {
                    const int dst = lru.crf[key] >= 2.0f ? moe_cache_lru::ARC_LIST_T2 : moe_cache_lru::ARC_LIST_T1;
                    lru.move(slot, dst);
                } else {
                    lru.move(slot, lru.class_of(key));
                }
            }
            lru.n_filled = (int32_t) keep.size();
            if (lru.arc_enabled) {
                lru.arc_sync_lengths_force();
                CHECK(lru.arc_t1_len + lru.arc_t2_len == lru.n_filled);
            }
        }

        size_t hits_32 = 0, reqs_32 = 0;
        size_t total_hits = 0, total_reqs = 0;
        std::vector<moe_cache_lru::fill> fills;
        std::vector<moe_cache_lru::fill> cpu;
        for (int tok = 0; tok < 128; ++tok) {
            for (int32_t il = 0; il < n_layers; ++il) {
                const auto & ids = turn_routes[(size_t) tok * (size_t) n_layers + (size_t) il];
                size_t n_hit = 0;
                const bool ok = lru.plan(il, ids.data(), ids.size(), 1, n_used, 0,
                        [](size_t) -> size_t { return 0; }, fills, cpu, n_hit);
                CHECK(ok);
                if (tok < 32) {
                    hits_32 += n_hit;
                    reqs_32 += ids.size();
                }
                total_hits += n_hit;
                total_reqs += ids.size();
            }
        }
        if (lru.arc_enabled) {
            CHECK(lru.arc_t1_len + lru.arc_t2_len == lru.n_filled);
        }
        sim_result res;
        res.hit_32_pct  = reqs_32    > 0 ? 100.0 * (double) hits_32    / (double) reqs_32    : 0.0;
        res.hit_128_pct = total_reqs > 0 ? 100.0 * (double) total_hits / (double) total_reqs : 0.0;
        return res;
    };

    const sim_result cold = eval_turn(/*warm_start=*/false);
    const sim_result warm = eval_turn(/*warm_start=*/true);
    std::fprintf(stderr,
            "warmboot simulation (%s): 32tok cold=%.2f%% warm=%.2f%% (+%.2f pp) | 128tok cold=%.2f%% warm=%.2f%% (+%.2f pp)\n",
            use_arc ? "ARC" : "ClassLRU",
            cold.hit_32_pct,  warm.hit_32_pct,  warm.hit_32_pct  - cold.hit_32_pct,
            cold.hit_128_pct, warm.hit_128_pct, warm.hit_128_pct - cold.hit_128_pct);

    CHECK(warm.hit_32_pct  >= 85.0);
    CHECK(warm.hit_32_pct  - cold.hit_32_pct >= 25.0);
    CHECK(warm.hit_128_pct >= 85.0);
    CHECK(warm.hit_128_pct - cold.hit_128_pct >= 8.0);
}

int main() {
    test_fingerprint_and_mismatch_rejection();
    test_atomic_roundtrip_decay_and_guard();
    test_no_cache_disk_isolation_and_env_resolution();
    test_corrupt_and_unwritable_resilience();
    run_hit_rate_simulation(/*use_arc=*/false);
    run_hit_rate_simulation(/*use_arc=*/true);

    if (g_failures != 0) {
        std::fprintf(stderr, "test-moe-warmboot-profile: %d FAILED\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "test-moe-warmboot-profile: OK\n");
    return 0;
}
