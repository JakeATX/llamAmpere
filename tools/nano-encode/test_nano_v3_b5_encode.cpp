// Comprehensive CPU + CUDA verification harness for Nano 3-Slot Driver Pipeline.
// Portable across Linux and Windows MSVC. Zero competitor or AI names.

#define NANO_V3_B5_NO_MAIN
#include "nano_v3_b5_encode.cpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#if !defined(_WIN32)
#include <sys/wait.h>
#endif

namespace {

static std::string sha256_bytes_hex(const uint8_t * data, size_t nbytes) {
    return raw_sha256_bytes_hex(data, nbytes);
}

static std::string sha256_file_hex(const fs::path & p) {
    std::string hex;
    return raw_sha256_file_hex(p, hex) ? hex : "MISSING";
}

static void set_env_var(const char * k, const char * v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string old_val;
    ScopedEnv(const char * k, const char * v) : key(k) {
        if (const char * prev = std::getenv(k)) {
            had = true;
            old_val = prev;
        }
        set_env_var(k, v);
    }
    ~ScopedEnv() {
        set_env_var(key.c_str(), had ? old_val.c_str() : nullptr);
    }
};

static void fill_normal_f32(float * dst, size_t n, uint64_t seed, float scale = 0.04f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    for (size_t i = 0; i < n; ++i) dst[i] = nd(rng);
}

static void make_diag_plan_u(int64_t K, ggml_type type, uint64_t seed, ai4_v3_hess_plan & plan) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> ud(0.25, 4.0);
    std::vector<double> diag((size_t) K);
    for (int64_t i = 0; i < K; ++i) diag[(size_t) i] = ud(rng);
    if (!ai4_v3_build_hess_plan_diag_fp64(diag.data(), K, 256, type, 0.05, nullptr, plan)) {
        fprintf(stderr, "FATAL: make_diag_plan_u failed\n");
        std::exit(2);
    }
}

static void make_row_plan_u(int64_t M, int64_t br, uint64_t seed, ai4_v3_row_hess_plan & rplan) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 0.05);
    const int64_t r = 12;
    std::vector<double> B((size_t) r * (size_t) M);
    for (double & x : B) x = nd(rng);
    std::vector<double> A((size_t) M * (size_t) M, 0.0);
    for (int64_t i = 0; i < M; ++i) A[(size_t) i * M + i] = 1.0;
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t i = 0; i < M; ++i) {
            const double bi = B[(size_t) k * M + i];
            for (int64_t j = 0; j < M; ++j) A[(size_t) i * M + j] += bi * B[(size_t) k * M + j];
        }
    }
    if (!ai4_v3_build_row_hess_plan_fp64(A.data(), M, br, 0.05, rplan)) {
        fprintf(stderr, "FATAL: make_row_plan_u failed\n");
        std::exit(2);
    }
}

// =================================================================================================
// CPU Unit Tests (deterministic mock, validation, tier profiles & real CPU encode)
// =================================================================================================

static int test_kill_switches() {
    printf("[T1] Kill switches (AMP_NANO_PIPE, AMP_ENC_BATCH, AMP_ENC_CTX, LLAMA_DEFAULTS)...\n");
    int fail = 0;
    {
        ScopedEnv e1("AMP_NANO_PIPE", nullptr);
        ScopedEnv e2("AMP_ENC_BATCH", nullptr);
        ScopedEnv e3("AMP_ENC_CTX", nullptr);
        ScopedEnv e4("LLAMA_DEFAULTS", nullptr);
        if (!nano_pipe_enabled()) { fprintf(stderr, "  FAIL: default pipe should be enabled\n"); fail++; }
        if (!nano_enc_ctx_enabled()) { fprintf(stderr, "  FAIL: default ctx should be enabled\n"); fail++; }
        if (nano_slot_cap_for_bucket(GGML_TYPE_AIT25V, 768, true) != 32) { fprintf(stderr, "  FAIL: down br=16 slot_cap != 32\n"); fail++; }
        if (nano_slot_cap_for_bucket(GGML_TYPE_AIT25V, 4096, false) != 8) { fprintf(stderr, "  FAIL: up slot_cap != 8\n"); fail++; }
        if (nano_slot_cap_for_bucket(GGML_TYPE_AIT5V_U2_512, 768, false) != 16) { fprintf(stderr, "  FAIL: ait5v slot_cap != 16\n"); fail++; }
    }
    {
        ScopedEnv e1("AMP_NANO_PIPE", "0");
        ScopedEnv e2("AMP_ENC_BATCH", nullptr);
        ScopedEnv e4("LLAMA_DEFAULTS", nullptr);
        if (nano_pipe_enabled()) { fprintf(stderr, "  FAIL: AMP_NANO_PIPE=0 did not disable pipe\n"); fail++; }
    }
    {
        ScopedEnv e1("AMP_NANO_PIPE", "1");
        ScopedEnv e2("AMP_ENC_BATCH", "1");
        ScopedEnv e4("LLAMA_DEFAULTS", nullptr);
        if (nano_pipe_enabled()) { fprintf(stderr, "  FAIL: AMP_ENC_BATCH=1 did not fall back to serial\n"); fail++; }
    }
    {
        ScopedEnv e1("AMP_NANO_PIPE", "1");
        ScopedEnv e2("AMP_ENC_BATCH", "8");
        ScopedEnv e4("LLAMA_DEFAULTS", nullptr);
        if (!nano_pipe_enabled()) { fprintf(stderr, "  FAIL: AMP_ENC_BATCH=8 should keep pipe enabled\n"); fail++; }
        if (nano_slot_cap_for_bucket(GGML_TYPE_AIT25V, 768, true) != 8) { fprintf(stderr, "  FAIL: AMP_ENC_BATCH=8 slot_cap != 8\n"); fail++; }
    }
    {
        ScopedEnv e1("AMP_NANO_PIPE", nullptr);
        ScopedEnv e2("AMP_ENC_BATCH", nullptr);
        ScopedEnv e3("AMP_ENC_CTX", "0");
        ScopedEnv e4("LLAMA_DEFAULTS", nullptr);
        if (!nano_pipe_enabled()) { fprintf(stderr, "  FAIL: AMP_ENC_CTX=0 should still allow pipe\n"); fail++; }
        if (nano_enc_ctx_enabled()) { fprintf(stderr, "  FAIL: AMP_ENC_CTX=0 did not disable ctx\n"); fail++; }
    }
    {
        ScopedEnv e1("AMP_NANO_PIPE", "1");
        ScopedEnv e2("AMP_ENC_BATCH", nullptr);
        ScopedEnv e4("LLAMA_DEFAULTS", "legacy");
        if (nano_pipe_enabled() || nano_enc_ctx_enabled()) {
            fprintf(stderr, "  FAIL: LLAMA_DEFAULTS=legacy did not disable pipe/ctx\n");
            fail++;
        }
    }
    printf("  -> %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail;
}

static int test_tier_profiles_and_validation() {
    printf("[T6] Tier profiles (legacy5/v2-5/cold175-6), bounds checks, format/K check & digest sidecar...\n");
    int fail = 0;
    const fs::path tmp_dir = fs::temp_directory_path() / "test_nano_pipe_t6";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    auto write_tsv = [&](const std::string & fn, const std::string & content) {
        fs::path p = tmp_dir / fn;
        std::ofstream ofs(p);
        ofs << content;
        return p;
    };
    auto make_row = [](int layer, const char * role, int val) {
        std::ostringstream ss;
        ss << layer << " " << role;
        for (int e = 0; e < E_NANO; ++e) ss << " " << (e == 0 ? val : 0);
        ss << "\n";
        return ss.str();
    };

    // 6a: v2-5 profile via TSV header
    {
        const fs::path p = write_tsv("v2_5.tsv", "# tier_profile: v2-5\n" + make_row(3, "up", 1) + make_row(3, "down", 3));
        std::map<std::pair<int, std::string>, std::vector<int>> plan;
        NanoTierProfile prof;
        std::string err;
        if (!load_tsv_plan(p.string(), "", plan, prof, &err) ||
            prof.type_of(1) != GGML_TYPE_AIT35V2 ||
            prof.type_of(2) != GGML_TYPE_AIT3V2 ||
            prof.type_of(3) != GGML_TYPE_AIT25V2 ||
            prof.type_of(4) != GGML_TYPE_AIT2V) {
            fprintf(stderr, "  FAIL 6a: v2-5 profile parse failed (%s)\n", err.c_str());
            fail++;
        }
        // Conflicting CLI profile must fail closed
        if (load_tsv_plan(p.string(), "legacy5", plan, prof, &err)) {
            fprintf(stderr, "  FAIL 6a: CLI vs TSV profile conflict should fail\n");
            fail++;
        }
    }

    // 6b: cold175-6 (6 tiers: 0..5) succeeds on tier 5, rejects tier 6 (OOB!)
    {
        const fs::path p_ok = write_tsv("c175_6.tsv", "# tier_profile: cold175-6\n" + make_row(3, "up", 5) + make_row(3, "down", 5));
        std::map<std::pair<int, std::string>, std::vector<int>> plan;
        NanoTierProfile prof;
        std::string err;
        if (!load_tsv_plan(p_ok.string(), "", plan, prof, &err) ||
            prof.num_tiers() != 6 || prof.type_of(5) != GGML_TYPE_AIT175V) {
            fprintf(stderr, "  FAIL 6b: cold175-6 parse failed (%s)\n", err.c_str());
            fail++;
        }
        const fs::path p_oob = write_tsv("c175_oob.tsv", "# tier_profile: legacy5\n" + make_row(3, "up", 5));
        if (load_tsv_plan(p_oob.string(), "", plan, prof, &err)) {
            fprintf(stderr, "  FAIL 6b: out-of-range tier 5 on legacy5 should fail\n");
            fail++;
        }
    }

    // 6c: Unsupported format (AIT15V) and duplicate (layer, role) rejected
    {
        const fs::path p_badfmt = write_tsv("badfmt.tsv", "# tier_formats: MXFP4 AIT35V2 AIT15V\n" + make_row(3, "up", 2));
        std::map<std::pair<int, std::string>, std::vector<int>> plan;
        NanoTierProfile prof;
        std::string err;
        if (load_tsv_plan(p_badfmt.string(), "", plan, prof, &err)) {
            fprintf(stderr, "  FAIL 6c: unsupported AIT15V should fail\n");
            fail++;
        }
        const fs::path p_dup = write_tsv("dup.tsv", make_row(3, "up", 1) + make_row(3, "up", 2));
        if (load_tsv_plan(p_dup.string(), "", plan, prof, &err)) {
            fprintf(stderr, "  FAIL 6c: duplicate (layer,role) should fail\n");
            fail++;
        }
    }

    // 6d: Format/K geometry check catches AIT5V on Nano up (K=768 not multiple of 512)
    if (mat_bytes_for_type(GGML_TYPE_AIT5V_U2_512, 4096, 768) != 0 ||
        mat_bytes_for_type(GGML_TYPE_AIT5V_U2_512, 768, 4096) == 0 ||
        mat_bytes_for_type(GGML_TYPE_AIT35V2, 4096, 768) == 0 ||
        mat_bytes_for_type(GGML_TYPE_AIT175V, 768, 4096) == 0) {
        fprintf(stderr, "  FAIL 6d: mat_bytes_for_type geometry check failed\n");
        fail++;
    }

    // 6e: Bucket SHA-256 sidecar verification catches silent corruption on resume
    {
        const fs::path bp = tmp_dir / "layer_03.down.b1.bin";
        std::vector<uint8_t> data(256, 0x3Cu);
        if (!write_bucket_atomic_with_digest(bp, data.data(), data.size()) ||
            !bucket_complete_on_disk(bp, data.size(), false)) {
            fprintf(stderr, "  FAIL 6e: valid bucket sidecar check failed\n");
            fail++;
        }
        // Flip 1 byte in .bin without updating .sha256 -> must NOT be skipped as complete!
        data[17] ^= 0xFFu;
        write_file_atomic(bp, data.data(), data.size());
        if (bucket_complete_on_disk(bp, data.size(), false)) {
            fprintf(stderr, "  FAIL 6e: corrupted bucket falsely passed sidecar digest check\n");
            fail++;
        }
    }

    fs::remove_all(tmp_dir);
    printf("  -> %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail;
}

static void mock_encode_one(const float * W, int64_t M, int64_t K, uint8_t * dst, size_t dst_nbytes, uint8_t tag) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t) tag;
    const size_t n = (size_t) M * (size_t) K;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &W[i], 4);
        h ^= (uint64_t) bits + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    for (size_t b = 0; b < dst_nbytes; ++b) {
        h ^= h >> 12; h ^= h << 25; h ^= h >> 27;
        dst[b] = (uint8_t) (((h * 0x2545F4914F6CDD1DULL) >> 56) & 0xFFu);
    }
    if (dst_nbytes >= 4) {
        dst[0] = 0xA5u;
        dst[1] = tag;
    }
}

static int test_pipeline_order_and_retry_storm() {
    printf("[T2+T3] 3-slot pipeline order, short layers, multi-bucket, mixed plans & retry storms...\n");
    int fail = 0;
    const fs::path tmp_dir = fs::temp_directory_path() / "test_nano_pipe_t2";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    const int64_t M = 32, K = 256;
    const size_t mb = 128;

    ai4_v3_hess_plan cplan_diag{};
    make_diag_plan_u(K, GGML_TYPE_AIT25V, 11, cplan_diag);
    ai4_v3_row_hess_plan rplan_ok{};
    make_row_plan_u(M, 16, 22, rplan_ok);

    std::atomic<int> val_calls{ 0 };
    std::atomic<int> single_calls{ 0 };
    std::atomic<int> batch_calls{ 0 };

    NanoEncodeBackend be;
    be.encode_single = [&](AitvlEncCtx *, ggml_type, int64_t m, int64_t k, const AitvlBatchExpert & ex) -> int {
        single_calls.fetch_add(1, std::memory_order_relaxed);
        if (!ex.W_host || !ex.dst_host) return 1;
        if (ex.row_plan && !ex.row_plan->U_O.empty() && ex.row_plan->M == m && ex.row_plan->U_O.size() < (size_t) m * (size_t) m) return 3;
        const uint8_t tag = (ex.row_plan != nullptr) ? 2u : 1u;
        mock_encode_one(ex.W_host, m, k, ex.dst_host, ex.dst_nbytes, tag);
        return 0;
    };
    be.encode_batch = [&](AitvlEncCtx *, int, ggml_type gtype, int64_t m, int64_t k,
                          AitvlBatchExpert * exs, int n, AitvlBatchStats * st) -> int {
        batch_calls.fetch_add(1, std::memory_order_relaxed);
        if (st) { *st = AitvlBatchStats{}; st->num_batches = 1; }
        for (int i = 0; i < n; ++i) {
            if (aitvl_batch_is_ait5v_type(gtype) && exs[i].row_plan != nullptr) {
                exs[i].rc = -31;
                exs[i].needs_retry = true;
                if (st) st->num_retries++;
                continue;
            }
            if ((i % 3) == 1) {
                exs[i].rc = -31;
                exs[i].needs_retry = true;
                if (st) st->num_retries++;
                continue;
            }
            const uint8_t tag = (exs[i].row_plan != nullptr) ? 2u : 1u;
            mock_encode_one(exs[i].W_host, m, k, exs[i].dst_host, exs[i].dst_nbytes, tag);
            exs[i].rc = 0;
            exs[i].needs_retry = false;
        }
        return 0;
    };
    be.validate = [&](ggml_type, const uint8_t * data, size_t nbytes, int64_t) -> bool {
        val_calls.fetch_add(1, std::memory_order_relaxed);
        return nbytes == mb && data[0] == 0xA5u;
    };
    be.write_atomic = write_bucket_atomic_with_digest;

    NanoThreeSlotPipeline pipe(4, 3, be);

    const int bucket_sizes[4] = { 1, 3, 65, 10 };
    const ggml_type bucket_types[4] = { GGML_TYPE_AIT35V, GGML_TYPE_AIT3V, GGML_TYPE_AIT25V, GGML_TYPE_AIT5V_U2_512 };
    const char * bucket_names[4] = { "AIT35V", "AIT3V", "AIT25V", "AIT5V" };
    const int bucket_caps[4]  = { 8, 8, 8, 4 };

    std::vector<std::shared_ptr<NanoBucketJob>> jobs;
    std::vector<std::string> expected_shas(4);
    int expected_total = 0;

    for (int bi = 0; bi < 4; ++bi) {
        auto job = std::make_shared<NanoBucketJob>();
        job->bucket_id = bi + 1;
        job->fmt_name  = bucket_names[bi];
        job->gtype     = bucket_types[bi];
        job->M         = M;
        job->K         = K;
        job->mb        = mb;
        job->slot_cap  = bucket_caps[bi];
        job->role      = "down";
        job->tname     = "blk.03.ffn_down_exps.weight";
        job->dst_path  = tmp_dir / ("b" + std::to_string(bi + 1) + ".bin");
        job->row_plan  = (bi == 3) ? &rplan_ok : nullptr;
        for (int e = 0; e < bucket_sizes[bi]; ++e) job->es.push_back(bi * 100 + e);
        expected_total += bucket_sizes[bi];

        std::vector<uint8_t> ref_buf((size_t) bucket_sizes[bi] * mb);
        std::vector<float> W_tmp((size_t) M * (size_t) K);
        for (int e = 0; e < bucket_sizes[bi]; ++e) {
            const int eid = job->es[(size_t) e];
            fill_normal_f32(W_tmp.data(), W_tmp.size(), 1000ULL + (uint64_t) eid);
            const bool use_rp = (bi == 3) || (bi == 2 && (e % 2 == 0));
            mock_encode_one(W_tmp.data(), M, K, ref_buf.data() + (size_t) e * mb, mb, use_rp ? 2u : 1u);
        }
        expected_shas[(size_t) bi] = sha256_bytes_hex(ref_buf.data(), ref_buf.size());

        job->prep_fn = [&, bi](size_t bidx, int eid, NanoPreparedExpert & it, std::string &) -> int {
            fill_normal_f32(it.W_ptr, (size_t) M * (size_t) K, 1000ULL + (uint64_t) eid);
            it.shared_col_plan = &cplan_diag;
            if (bi == 2) it.row_plan = ((bidx % 2) == 0) ? &rplan_ok : nullptr;
            it.opts.use_ldlq = true;
            return 0;
        };
        jobs.push_back(job);
    }

    NanoPipeStats st{};
    std::string err;
    const int rc = pipe.run_buckets(jobs, st, err);
    if (rc != 0) {
        fprintf(stderr, "  FAIL: run_buckets rc=%d err=%s\n", rc, err.c_str());
        fail++;
    }
    if (val_calls.load() != expected_total || st.encoded != expected_total) {
        fprintf(stderr, "  FAIL: validated=%d encoded=%lld expected=%d\n", val_calls.load(), (long long) st.encoded, expected_total);
        fail++;
    }
    if (st.n_retries < 10) {
        fprintf(stderr, "  FAIL: expected retry storm (>=10), got %lld\n", (long long) st.n_retries);
        fail++;
    }
    for (int bi = 0; bi < 4; ++bi) {
        const std::string got = sha256_file_hex(jobs[(size_t) bi]->dst_path);
        if (got != expected_shas[(size_t) bi]) {
            fprintf(stderr, "  FAIL: bucket %d SHA mismatch got=%s exp=%s\n", bi + 1, got.c_str(), expected_shas[(size_t) bi].c_str());
            fail++;
        }
    }

    // Early brc != 0 without per-expert needs_retry flag -> retry-all recovery
    {
        NanoEncodeBackend be2 = be;
        be2.encode_batch = [](AitvlEncCtx *, int, ggml_type, int64_t, int64_t, AitvlBatchExpert *, int, AitvlBatchStats *) -> int {
            return -10;
        };
        std::vector<NanoPreparedExpert> items(4);
        std::vector<float> W((size_t) 4 * M * K, 0.1f);
        std::vector<uint8_t> dst(4 * mb, 0);
        for (int i = 0; i < 4; ++i) {
            items[(size_t) i].expert_id = i;
            items[(size_t) i].W_ptr = W.data() + (size_t) i * M * K;
            items[(size_t) i].dst_ptr = dst.data() + (size_t) i * mb;
            items[(size_t) i].dst_nbytes = mb;
            items[(size_t) i].shared_col_plan = &cplan_diag;
        }
        NanoPipeStats st2{};
        std::string err2;
        const int rc2 = nano_encode_slot_grouped(nullptr, be2, GGML_TYPE_AIT25V, M, K, 4, items, 4, st2, err2);
        if (rc2 != 0 || st2.n_retries != 4) {
            fprintf(stderr, "  FAIL: early brc!=0 retry-all recovery failed rc=%d retries=%lld\n", rc2, (long long) st2.n_retries);
            fail++;
        }
    }

    fs::remove_all(tmp_dir);
    printf("  -> %s (validated=%d batches=%lld retries=%lld single=%d)\n",
           fail == 0 ? "PASS" : "FAIL", val_calls.load(), (long long) st.n_batches, (long long) st.n_retries, single_calls.load());
    return fail;
}

static int test_error_cancel_and_short_anchor() {
    printf("[T4] Error/cancel shutdown (Stage 1/2/3 errors, exceptions, short-anchor U_O rc=3)...\n");
    int fail = 0;
    const fs::path tmp_dir = fs::temp_directory_path() / "test_nano_pipe_t4";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    const int64_t M = 32, K = 256;
    const size_t mb = 128;
    ai4_v3_hess_plan cplan{};
    make_diag_plan_u(K, GGML_TYPE_AIT25V, 33, cplan);

    auto make_ok_backend = [&]() {
        NanoEncodeBackend be;
        be.encode_single = [&](AitvlEncCtx *, ggml_type, int64_t m, int64_t k, const AitvlBatchExpert & ex) -> int {
            if (ex.row_plan && !ex.row_plan->U_O.empty() && ex.row_plan->M == m && ex.row_plan->U_O.size() < (size_t) m * (size_t) m) return 3;
            mock_encode_one(ex.W_host, m, k, ex.dst_host, ex.dst_nbytes, 1u);
            return 0;
        };
        be.encode_batch = [&](AitvlEncCtx *, int, ggml_type, int64_t m, int64_t k, AitvlBatchExpert * exs, int n, AitvlBatchStats * st) -> int {
            if (st) { *st = AitvlBatchStats{}; st->num_batches = 1; }
            for (int i = 0; i < n; ++i) {
                if (exs[i].row_plan && !exs[i].row_plan->U_O.empty() && exs[i].row_plan->M == m && exs[i].row_plan->U_O.size() < (size_t) m * (size_t) m) {
                    exs[i].rc = 3;
                    exs[i].needs_retry = true;
                    continue;
                }
                mock_encode_one(exs[i].W_host, m, k, exs[i].dst_host, exs[i].dst_nbytes, 1u);
                exs[i].rc = 0;
                exs[i].needs_retry = false;
            }
            return 0;
        };
        be.validate = [&](ggml_type, const uint8_t * d, size_t n, int64_t) -> bool { return n == mb && d[0] == 0xA5u; };
        be.write_atomic = write_bucket_atomic_with_digest;
        return be;
    };

    auto make_job = [&](const std::string & name, int n_ex, std::function<int(size_t, int, NanoPreparedExpert &, std::string &)> prep) {
        auto j = std::make_shared<NanoBucketJob>();
        j->bucket_id = 3; j->fmt_name = "AIT25V"; j->gtype = GGML_TYPE_AIT25V; j->M = M; j->K = K; j->mb = mb; j->slot_cap = 4;
        j->role = "down"; j->tname = "blk.03.ffn_down_exps.weight"; j->dst_path = tmp_dir / name;
        for (int i = 0; i < n_ex; ++i) j->es.push_back(i);
        j->prep_fn = std::move(prep);
        return j;
    };

    // Case 4a: Stage 1 error (short read rc=3 on expert 7)
    {
        NanoThreeSlotPipeline pipe(4, 2, make_ok_backend());
        std::vector<std::shared_ptr<NanoBucketJob>> jobs = {
            make_job("fail_s1.bin", 20, [&](size_t, int eid, NanoPreparedExpert & it, std::string & perr) -> int {
                if (eid == 7) { perr = "injected short read"; return 3; }
                it.shared_col_plan = &cplan;
                return 0;
            })
        };
        NanoPipeStats st{}; std::string err;
        const int rc = pipe.run_buckets(jobs, st, err);
        if (rc != 3 || fs::exists(tmp_dir / "fail_s1.bin")) {
            fprintf(stderr, "  FAIL 4a: expected rc=3 & no file, got rc=%d exists=%d\n", rc, (int) fs::exists(tmp_dir / "fail_s1.bin"));
            fail++;
        }
    }

    // Case 4b: Stage 1 exception (caught cleanly -> rc=7, zero terminate/deadlock)
    {
        NanoThreeSlotPipeline pipe(4, 2, make_ok_backend());
        std::vector<std::shared_ptr<NanoBucketJob>> jobs = {
            make_job("fail_exc.bin", 16, [&](size_t, int eid, NanoPreparedExpert & it, std::string &) -> int {
                if (eid == 5) throw std::runtime_error("injected worker boom");
                it.shared_col_plan = &cplan;
                return 0;
            })
        };
        NanoPipeStats st{}; std::string err;
        const int rc = pipe.run_buckets(jobs, st, err);
        if (rc != 7 || fs::exists(tmp_dir / "fail_exc.bin")) {
            fprintf(stderr, "  FAIL 4b: expected rc=7 & no file, got rc=%d\n", rc);
            fail++;
        }
    }

    // Case 4c: Stage 2 short-anchor U_O (rc=3 from batch + retry -> pipeline returns rc=4)
    {
        ai4_v3_row_hess_plan bad_rp{};
        bad_rp.M = M;
        bad_rp.br = 16;
        bad_rp.U_O.assign(10, 1.0f);
        NanoThreeSlotPipeline pipe(2, 2, make_ok_backend());
        std::vector<std::shared_ptr<NanoBucketJob>> jobs = {
            make_job("fail_uo.bin", 8, [&](size_t, int eid, NanoPreparedExpert & it, std::string &) -> int {
                it.shared_col_plan = &cplan;
                if (eid == 0) it.row_plan = &bad_rp;
                return 0;
            })
        };
        NanoPipeStats st{}; std::string err;
        const int rc = pipe.run_buckets(jobs, st, err);
        if (rc != 4 || fs::exists(tmp_dir / "fail_uo.bin") || st.n_retries < 1) {
            fprintf(stderr, "  FAIL 4c: expected rc=4, retry>=1, no file; got rc=%d retries=%lld\n", rc, (long long) st.n_retries);
            fail++;
        }
    }

    // Case 4d: Stage 3 validation failure (rc=5, no file committed)
    {
        NanoEncodeBackend be = make_ok_backend();
        std::atomic<int> seen{ 0 };
        be.validate = [&](ggml_type, const uint8_t *, size_t, int64_t) -> bool {
            return seen.fetch_add(1) != 6;
        };
        NanoThreeSlotPipeline pipe(3, 3, be);
        std::vector<std::shared_ptr<NanoBucketJob>> jobs = {
            make_job("fail_val.bin", 20, [&](size_t, int, NanoPreparedExpert & it, std::string &) -> int {
                it.shared_col_plan = &cplan;
                return 0;
            })
        };
        NanoPipeStats st{}; std::string err;
        const int rc = pipe.run_buckets(jobs, st, err);
        if (rc != 5 || fs::exists(tmp_dir / "fail_val.bin")) {
            fprintf(stderr, "  FAIL 4d: expected rc=5 & no file, got rc=%d\n", rc);
            fail++;
        }
    }

    // Case 4e: Stage 3 atomic write failure (rc=6)
    {
        NanoEncodeBackend be = make_ok_backend();
        be.write_atomic = [](const fs::path &, const uint8_t *, size_t) -> bool { return false; };
        NanoThreeSlotPipeline pipe(2, 2, be);
        std::vector<std::shared_ptr<NanoBucketJob>> jobs = {
            make_job("fail_wr.bin", 6, [&](size_t, int, NanoPreparedExpert & it, std::string &) -> int {
                it.shared_col_plan = &cplan;
                return 0;
            })
        };
        NanoPipeStats st{}; std::string err;
        const int rc = pipe.run_buckets(jobs, st, err);
        if (rc != 6) {
            fprintf(stderr, "  FAIL 4e: expected rc=6, got rc=%d\n", rc);
            fail++;
        }
    }

    fs::remove_all(tmp_dir);
    printf("  -> %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail;
}

static int test_real_small_encode_parity(bool force_cpu) {
    printf("[T5] Real %s encoder bit-exact parity via NanoThreeSlotPipeline (AIT25V M=32 K=256 br=16, N=5)...\n",
           force_cpu ? "CPU" : "default");
    int fail = 0;
    const fs::path tmp_dir = fs::temp_directory_path() / "test_nano_pipe_t5";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    const ggml_type gtype = GGML_TYPE_AIT25V;
    const int64_t M = 32, K = 256;
    const size_t mb = mat_bytes_for_type(gtype, M, K);
    const int N = 5;

    ai4_v3_row_hess_plan rplan{};
    make_row_plan_u(M, 16, 777, rplan);
    std::vector<ai4_v3_hess_plan> cplans((size_t) N);
    std::vector<std::vector<float>> Ws((size_t) N, std::vector<float>((size_t) M * (size_t) K));
    for (int i = 0; i < N; ++i) {
        make_diag_plan_u(K, gtype, 900ULL + (uint64_t) i, cplans[(size_t) i]);
        fill_normal_f32(Ws[(size_t) i].data(), Ws[(size_t) i].size(), 2000ULL + (uint64_t) i);
    }

    NanoEncodeBackend be = nano_make_default_backend();
    if (force_cpu) {
        be.encode_single = [](AitvlEncCtx *, ggml_type gt, int64_t m, int64_t k, const AitvlBatchExpert & ex) -> int {
            if (ex.row_plan && !ex.row_plan->U_O.empty()) {
                return aitvl_cpu_encode_twosided(gt, ex.W_host, m, k, ex.col_plan, ex.row_plan, ex.pis_host, ex.opts, ex.dst_host, ex.dst_nbytes) ? 0 : 4;
            }
            return aitvl_cpu_encode_tensor_ex(gt, ex.W_host, m, k, ex.col_plan, ex.pis_host, ex.opts, ex.dst_host, ex.dst_nbytes) ? 0 : 4;
        };
        be.encode_batch = [&](AitvlEncCtx * ctx, int, ggml_type gt, int64_t m, int64_t k, AitvlBatchExpert * exs, int n, AitvlBatchStats * st) -> int {
            if (st) { *st = AitvlBatchStats{}; st->num_batches = 1; }
            int ferr = 0;
            for (int i = 0; i < n; ++i) {
                exs[i].rc = be.encode_single(ctx, gt, m, k, exs[i]);
                exs[i].needs_retry = (exs[i].rc != 0);
                if (exs[i].rc != 0 && ferr == 0) ferr = exs[i].rc;
            }
            return ferr;
        };
    }

    std::vector<uint8_t> ser_buf((size_t) N * mb);
    for (int i = 0; i < N; ++i) {
        AitvlBatchExpert ex{};
        ex.W_host = Ws[(size_t) i].data();
        ex.col_plan = &cplans[(size_t) i];
        ex.row_plan = &rplan;
        ex.opts.use_ldlq = true;
        ex.dst_host = ser_buf.data() + (size_t) i * mb;
        ex.dst_nbytes = mb;
        const int rc = be.encode_single(nullptr, gtype, M, K, ex);
        if (rc != 0 || !nano_validate_expert_data(gtype, ex.dst_host, mb, K)) {
            fprintf(stderr, "  FAIL: serial encode/validate failed i=%d rc=%d\n", i, rc);
            fail++;
        }
    }
    const std::string ser_sha = sha256_bytes_hex(ser_buf.data(), ser_buf.size());

    auto job = std::make_shared<NanoBucketJob>();
    job->bucket_id = 3; job->fmt_name = "AIT25V"; job->gtype = gtype; job->M = M; job->K = K; job->mb = mb; job->slot_cap = 2;
    job->role = "down"; job->tname = "blk.03.ffn_down_exps.weight"; job->dst_path = tmp_dir / "pipe.bin";
    job->row_plan = &rplan;
    for (int i = 0; i < N; ++i) job->es.push_back(i);
    job->prep_fn = [&](size_t bidx, int, NanoPreparedExpert & it, std::string &) -> int {
        std::memcpy(it.W_ptr, Ws[bidx].data(), Ws[bidx].size() * sizeof(float));
        it.shared_col_plan = &cplans[bidx];
        it.opts.use_ldlq = true;
        return 0;
    };

    NanoThreeSlotPipeline pipe(2, 2, be);
    std::vector<std::shared_ptr<NanoBucketJob>> jobs = { job };
    NanoPipeStats st{};
    std::string err;
    const int prc = pipe.run_buckets(jobs, st, err);
    const std::string pipe_sha = sha256_file_hex(job->dst_path);
    if (prc != 0 || pipe_sha != ser_sha) {
        fprintf(stderr, "  FAIL: prc=%d err=%s ser_sha=%s pipe_sha=%s\n", prc, err.c_str(), ser_sha.c_str(), pipe_sha.c_str());
        fail++;
    }
    fs::remove_all(tmp_dir);
    printf("  -> %s (sha=%s)\n", fail == 0 ? "PASS" : "FAIL", pipe_sha.substr(0, 16).c_str());
    return fail;
}

#ifdef GGML_USE_CUDA
// =================================================================================================
// Portable Synthetic Nano Layer Fixture Writers (GGUF + .ampcal + .ampyaqa v5 + plan.tsv)
// =================================================================================================

struct TestYaqaFileHdr {
    char     magic[8];
    uint32_t version;
    uint32_t endian_magic;
    uint64_t model_file_size;
    uint8_t  model_sha256[32];
    uint64_t toc_off;
    uint64_t toc_size;
    uint64_t toc_count;
    uint8_t  toc_sha256[32];
};

static bool write_synthetic_yaqa_v5(
        const fs::path & path,
        const std::string & tensor_name,
        int64_t M, int64_t K, int64_t E,
        uint64_t seed,
        const std::array<uint8_t, 32> & model_sha,
        uint64_t model_sz) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 0.05);
    const int64_t r = 16;
    std::vector<double> B((size_t) r * (size_t) M);
    for (double & x : B) x = nd(rng);
    std::vector<double> A((size_t) M * (size_t) M, 0.0);
    for (int64_t i = 0; i < M; ++i) A[(size_t) i * M + i] = 1.0;
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t i = 0; i < M; ++i) {
            const double bi = B[(size_t) k * M + i];
            for (int64_t j = 0; j < M; ++j) A[(size_t) i * M + j] += bi * B[(size_t) k * M + j];
        }
    }
    const size_t ntri = (size_t) M * (size_t) (M + 1) / 2u;
    std::vector<float> payload(ntri + 2u * (size_t) E, 1.0f);
    size_t pos = 0;
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = i; j < M; ++j) payload[pos++] = (float) A[(size_t) i * M + j];
    }
    for (int64_t e = 0; e < E; ++e) {
        payload[ntri + (size_t) e] = 1.0f;
        payload[ntri + (size_t) E + (size_t) e] = 1.0f / (float) E;
    }

    amp::Sha256 psha;
    psha.update(payload.data(), payload.size() * sizeof(float));
    const auto entry_sha = psha.finish();

    const uint64_t entry_off = sizeof(TestYaqaFileHdr);
    const uint64_t entry_sz  = (uint64_t) payload.size() * sizeof(float);

    std::vector<char> toc;
    auto push_bytes = [&](const void * src, size_t n) {
        const char * cp = reinterpret_cast<const char *>(src);
        toc.insert(toc.end(), cp, cp + n);
    };
    const uint32_t slen = (uint32_t) tensor_name.size();
    const uint8_t a_is_diag = 3u;
    const double raw_trace = 1.0;
    push_bytes(&slen, 4);
    push_bytes(tensor_name.data(), slen);
    push_bytes(&M, 8);
    push_bytes(&K, 8);
    push_bytes(&E, 8);
    push_bytes(&a_is_diag, 1);
    push_bytes(&raw_trace, 8);
    push_bytes(&entry_off, 8);
    push_bytes(&entry_sz, 8);
    push_bytes(entry_sha.data(), 32);
    const uint64_t ple_sz = 0;
    const uint8_t ple_sha[32] = {};
    push_bytes(&ple_sz, 8);
    push_bytes(ple_sha, 32);

    amp::Sha256 tsha;
    tsha.update(toc.data(), toc.size());
    const auto toc_sha = tsha.finish();

    TestYaqaFileHdr hdr{};
    std::memcpy(hdr.magic, "AMPYAQ01", 8);
    hdr.version = amp::AMPYAQ_VERSION;
    hdr.endian_magic = amp::AMPCAL_ENDIAN_LE;
    hdr.model_file_size = model_sz;
    std::memcpy(hdr.model_sha256, model_sha.data(), 32);
    hdr.toc_off = entry_off + entry_sz;
    hdr.toc_size = (uint64_t) toc.size();
    hdr.toc_count = 1u;
    std::memcpy(hdr.toc_sha256, toc_sha.data(), 32);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(payload.data()), (std::streamsize) entry_sz);
    ofs.write(toc.data(), (std::streamsize) toc.size());
    return (bool) ofs;
}

static bool write_synthetic_nano_gguf(const fs::path & path) {
    struct gguf_context * g = gguf_init_empty();
    if (!g) return false;
    struct ggml_init_params gp = { /*mem_size=*/16u << 20, /*mem_buffer=*/nullptr, /*no_alloc=*/true };
    struct ggml_context * ctx = ggml_init(gp);
    if (!ctx) { gguf_free(g); return false; }

    gguf_set_val_str(g, "general.architecture", "mistral");
    struct ggml_tensor * t_up   = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 768, 4096, E_NANO);
    struct ggml_tensor * t_down = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 4096, 768, E_NANO);
    ggml_set_name(t_up,   "blk.3.ffn_up_exps.weight");
    ggml_set_name(t_down, "blk.3.ffn_down_exps.weight");
    gguf_add_tensor(g, t_up);
    gguf_add_tensor(g, t_down);

    const bool ok_meta = gguf_write_to_file(g, path.string().c_str(), /*only_meta=*/true);
    gguf_free(g);
    ggml_free(ctx);
    if (!ok_meta) return false;

    std::unordered_map<std::string, NanoGgufTensorMeta> metas;
    uint64_t data_off = 0, cur_sz = 0;
    if (!get_gguf_tensor_meta(path.string(), metas, data_off, cur_sz)) return false;
    const uint64_t off_up   = metas.at("blk.3.ffn_up_exps.weight").offset;
    const uint64_t off_down = metas.at("blk.3.ffn_down_exps.weight").offset;

    const ggml_type_traits * mx = ggml_get_type_traits(GGML_TYPE_MXFP4);
    if (!mx || !mx->from_float_ref) return false;

    const uint64_t total_sz = std::max(off_up, off_down) + (uint64_t) E_NANO * MXFP4_MAT_BYTES;
    std::error_code ec;
    fs::resize_file(path, (uintmax_t) total_sz, ec);
    if (ec) return false;

    std::fstream fs_io(path, std::ios::binary | std::ios::in | std::ios::out);
    if (!fs_io) return false;

    std::vector<float> f32_row(4096);
    std::vector<uint8_t> mx_buf(MXFP4_MAT_BYTES);
    auto write_at = [&](uint64_t off, const uint8_t * buf, size_t len) -> bool {
        fs_io.seekp((std::streamoff) off, std::ios::beg);
        fs_io.write(reinterpret_cast<const char *>(buf), (std::streamsize) len);
        return (bool) fs_io;
    };

    const int n_unique = 96;
    for (int e = 0; e < n_unique; ++e) {
        std::mt19937_64 rng(0x55AA0000ULL + (uint64_t) e * 131ULL);
        std::normal_distribution<float> nd(0.0f, 0.04f);
        const size_t row_b = (4096 / 32) * 17;
        for (int r = 0; r < 768; ++r) {
            for (int c = 0; c < 4096; ++c) f32_row[(size_t) c] = nd(rng);
            mx->from_float_ref(f32_row.data(), mx_buf.data() + (size_t) r * row_b, 4096);
        }
        if (!write_at(off_down + (uint64_t) e * MXFP4_MAT_BYTES, mx_buf.data(), MXFP4_MAT_BYTES)) return false;
        if (!write_at(off_up   + (uint64_t) e * MXFP4_MAT_BYTES, mx_buf.data(), MXFP4_MAT_BYTES)) return false;
    }
    fs_io.flush();
    return (bool) fs_io;
}

static bool write_synthetic_nano_cal(
        const fs::path & path,
        const std::array<uint8_t, 32> & model_sha,
        uint64_t model_sz) {
    amp::AmpCalMetadata meta{};
    meta.model_sha256 = model_sha;
    meta.model_file_size = model_sz;
    meta.arch = "mistral";
    meta.n_tokens_cal = 4096;
    meta.n_chunks = 4;
    meta.n_layers = 40;

    amp::AmpTensorRecord tr_up{};
    tr_up.name = "blk.3.ffn_up_exps.weight";
    tr_up.ne[0] = 768; tr_up.ne[1] = 4096; tr_up.ne[2] = E_NANO;
    tr_up.layer_idx = 3; tr_up.hess_group_id = 0; tr_up.is_moe_3d = 1;
    meta.topology.tensors.push_back(tr_up);

    amp::AmpTensorRecord tr_dn{};
    tr_dn.name = "blk.3.ffn_down_exps.weight";
    tr_dn.ne[0] = 4096; tr_dn.ne[1] = 768; tr_dn.ne[2] = E_NANO;
    tr_dn.layer_idx = 3; tr_dn.hess_group_id = 1; tr_dn.is_moe_3d = 1;
    meta.topology.tensors.push_back(tr_dn);

    amp::AmpCalWriter wr;
    std::string err;
    if (!wr.open(path.string(), meta, &err)) { fprintf(stderr, "cal open: %s\n", err.c_str()); return false; }

    {
        const int64_t K = 768;
        amp::AmpHessGroupData g{};
        g.group_id = 0; g.rep_name = tr_up.name; g.K = K; g.n_experts = E_NANO;
        g.kind = amp::AMP_HESS_MOE_SHARED_PLUS_DIAG;
        g.shared_ntok = 4096.0;
        const size_t ntri = (size_t) K * (size_t) (K + 1) / 2u;
        g.shared_triu_f32.assign(ntri, 0.0f);
        std::mt19937_64 rng(0x7001);
        std::normal_distribution<double> nd(0.0, 0.03);
        std::vector<double> B((size_t) 12 * (size_t) K);
        for (double & x : B) x = nd(rng);
        size_t pos = 0;
        for (int64_t i = 0; i < K; ++i) {
            for (int64_t j = i; j < K; ++j) {
                double v = (i == j) ? 1.0 : 0.0;
                for (int r = 0; r < 12; ++r) v += B[(size_t) r * K + i] * B[(size_t) r * K + j];
                g.shared_triu_f32[pos++] = (float) v;
            }
        }
        g.diag_f64.assign((size_t) E_NANO * (size_t) K, 1.0);
        g.expert_counts.assign((size_t) E_NANO, 1024u);
        g.raw_expert_counts.assign((size_t) E_NANO, 1024u);
        if (!wr.write_hess_group(g, &err)) { fprintf(stderr, "cal write g0: %s\n", err.c_str()); return false; }
    }
    {
        const int64_t K = 4096;
        amp::AmpHessGroupData g{};
        g.group_id = 1; g.rep_name = tr_dn.name; g.K = K; g.n_experts = E_NANO;
        g.kind = amp::AMP_HESS_DIAG_ONLY;
        g.diag_f64.resize((size_t) E_NANO * (size_t) K);
        g.expert_counts.assign((size_t) E_NANO, 1024u);
        g.raw_expert_counts.assign((size_t) E_NANO, 1024u);
        std::mt19937_64 rng(0x8002);
        std::uniform_real_distribution<double> ud(0.25, 4.0);
        for (int64_t e = 0; e < E_NANO; ++e) {
            for (int64_t c = 0; c < K; ++c) g.diag_f64[(size_t) e * K + c] = ud(rng);
        }
        for (int64_t c = 0; c < 8; ++c) g.diag_f64[(size_t) 3 * K + c] = 0.0;
        if (!wr.write_hess_group(g, &err)) { fprintf(stderr, "cal write g1: %s\n", err.c_str()); return false; }
    }
    if (!wr.finalize(meta, &err)) { fprintf(stderr, "cal finalize: %s\n", err.c_str()); return false; }
    return true;
}

static int run_cli_cmd_with_env(const std::string & cmd, const std::vector<std::pair<std::string, std::string>> & envs) {
    std::vector<std::unique_ptr<ScopedEnv>> guards;
    guards.reserve(envs.size());
    for (const auto & kv : envs) {
        guards.push_back(std::make_unique<ScopedEnv>(kv.first.c_str(), kv.second.empty() ? nullptr : kv.second.c_str()));
    }
#if defined(_WIN32)
    const std::string run_s = "\"" + cmd + "\"";
    const int rc = std::system(run_s.c_str());
    return rc;
#else
    const int rc = std::system(cmd.c_str());
    if (rc < 0) return rc;
    return WIFEXITED(rc) ? WEXITSTATUS(rc) : 128;
#endif
}

static std::string quote_arg(const std::string & s) {
    return "\"" + s + "\"";
}

static int test_gpu_e2e_cli_and_speedup(const fs::path & bin_path, int n_down_b3, int n_down_b1, int n_up_b3) {
    printf("\n=== [G1] GPU E2E CLI SHA-256 Parity, V2 Profile, Speedup, Kill Switches & Resume ===\n");
    int fail = 0;
    const fs::path work = fs::temp_directory_path() / "test_nano_pipe_gpu_e2e";
    fs::remove_all(work);
    fs::create_directories(work);

    const fs::path gguf_p   = work / "nano_synth.gguf";
    const fs::path cal_p    = work / "nano_synth.ampcal";
    const fs::path yaqa_p   = work / "nano_synth.ampyaqa";
    const fs::path plan_p   = work / "plan.tsv";
    const fs::path plan_v2  = work / "plan_v2.tsv";

    printf("  Generating synthetic Nano layer fixture (512-exp GGUF, .ampcal, .ampyaqa v5)...\n");
    fflush(stdout);
    if (!write_synthetic_nano_gguf(gguf_p)) {
        fprintf(stderr, "  FAIL: GGUF fixture generation failed\n");
        return 1;
    }
    std::array<uint8_t, 32> gguf_sha{};
    uint64_t gguf_sz = 0;
    if (!amp::fingerprint_gguf_header(gguf_p.string(), gguf_sha, gguf_sz) ||
        !write_synthetic_nano_cal(cal_p, gguf_sha, gguf_sz) ||
        !write_synthetic_yaqa_v5(yaqa_p, "blk.3.ffn_down_exps.weight", 768, 4096, E_NANO, 0x9003, gguf_sha, gguf_sz)) {
        fprintf(stderr, "  FAIL: cal/yaqa fixture generation failed\n");
        return 1;
    }

    {
        std::ofstream ofs(plan_p);
        ofs << "# tier_profile: legacy5\n3 up";
        for (int e = 0; e < E_NANO; ++e) ofs << " " << (e < n_up_b3 ? 3 : 0);
        ofs << "\n3 down";
        for (int e = 0; e < E_NANO; ++e) {
            int b = 0;
            if (e < n_down_b3) b = 3;
            else if (e < n_down_b3 + n_down_b1) b = 1;
            ofs << " " << b;
        }
        ofs << "\n";
    }
    // V2 profile plan (4 down experts at AIT25V2 + 4 up at AIT25V2)
    {
        std::ofstream ofs(plan_v2);
        ofs << "# tier_profile: v2-5\n3 up";
        for (int e = 0; e < E_NANO; ++e) ofs << " " << (e < 2 ? 3 : 0);
        ofs << "\n3 down";
        for (int e = 0; e < E_NANO; ++e) ofs << " " << (e < 4 ? 3 : 0);
        ofs << "\n";
    }

    auto make_cmd = [&](const fs::path & plan_file, const fs::path & out_d) {
        std::ostringstream ss;
        ss << quote_arg(bin_path.string())
           << " -m " << quote_arg(gguf_p.string())
           << " --cal " << quote_arg(cal_p.string())
           << " --yaqa " << quote_arg(yaqa_p.string())
           << " --plan-tsv " << quote_arg(plan_file.string())
           << " --out-dir " << quote_arg(out_d.string())
           << " --layers 3:3";
        return ss.str();
    };

    const fs::path out_ser  = work / "out_serial";
    const fs::path out_pipe = work / "out_pipe";
    const fs::path out_v2_s = work / "out_v2_serial";
    const fs::path out_v2_p = work / "out_v2_pipe";
    const fs::path out_kb   = work / "out_kill_batch";
    const fs::path out_kc   = work / "out_kill_ctx";

    // 1. Serial baseline (AMP_NANO_PIPE=0, br=16)
    const auto ts0 = std::chrono::steady_clock::now();
    const int rc_ser = run_cli_cmd_with_env(make_cmd(plan_p, out_ser), { {"AMP_NANO_PIPE", "0"}, {"AMP_ENC_BATCH", ""}, {"AMP_ENC_CTX", ""} });
    const double ser_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
    if (rc_ser != 0) { fprintf(stderr, "  FAIL: serial CLI rc=%d\n", rc_ser); return 1; }

    // 2. 3-Slot Batched Pipeline (AMP_NANO_PIPE=1, br=16, B=32)
    const auto tp0 = std::chrono::steady_clock::now();
    const int rc_pipe = run_cli_cmd_with_env(make_cmd(plan_p, out_pipe), { {"AMP_NANO_PIPE", "1"}, {"AMP_ENC_BATCH", ""}, {"AMP_ENC_CTX", ""} });
    const double pipe_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    if (rc_pipe != 0) { fprintf(stderr, "  FAIL: 3-slot pipe CLI rc=%d\n", rc_pipe); return 1; }

    const std::vector<std::string> files = {
        "layer_03.up.b3.bin",
        "layer_03.down.b3.bin",
        "layer_03.down.b1.bin",
    };
    printf("  --- Whole-File SHA-256 Parity (Serial br=16 vs 3-Slot Batched br=16) ---\n");
    for (const auto & fn : files) {
        const std::string s_sha = sha256_file_hex(out_ser / fn);
        const std::string p_sha = sha256_file_hex(out_pipe / fn);
        const bool eq = (s_sha == p_sha && s_sha != "MISSING");
        printf("    %-22s | serial=%s | pipe=%s | %s\n", fn.c_str(), s_sha.substr(0, 16).c_str(), p_sha.substr(0, 16).c_str(), eq ? "EXACT MATCH" : "MISMATCH");
        if (!eq) fail++;
    }
    printf("  --- Wall-Clock Speedup (Total Layer: up=%d + down_b3=%d + down_b1=%d mats) ---\n", n_up_b3, n_down_b3, n_down_b1);
    printf("    Serial (AMP_NANO_PIPE=0): %.2f s | 3-Slot Batched (AMP_NANO_PIPE=1): %.2f s | Speedup: %.2fx\n",
           ser_s, pipe_s, pipe_s > 0.0 ? ser_s / pipe_s : 0.0);

    // 3. V2 profile (v2-5 -> AIT25V2) serial vs 3-slot SHA-256 parity
    const int rc_v2s = run_cli_cmd_with_env(make_cmd(plan_v2, out_v2_s), { {"AMP_NANO_PIPE", "0"}, {"AMP_ENC_BATCH", ""}, {"AMP_ENC_CTX", ""} });
    const int rc_v2p = run_cli_cmd_with_env(make_cmd(plan_v2, out_v2_p), { {"AMP_NANO_PIPE", "1"}, {"AMP_ENC_BATCH", ""}, {"AMP_ENC_CTX", ""} });
    const std::string v2s_dn = sha256_file_hex(out_v2_s / "layer_03.down.b3.bin");
    const std::string v2p_dn = sha256_file_hex(out_v2_p / "layer_03.down.b3.bin");
    const std::string v2s_up = sha256_file_hex(out_v2_s / "layer_03.up.b3.bin");
    const std::string v2p_up = sha256_file_hex(out_v2_p / "layer_03.up.b3.bin");
    const bool v2_ok = (rc_v2s == 0 && rc_v2p == 0 && v2s_dn == v2p_dn && v2s_up == v2p_up && v2s_dn != "MISSING");
    printf("  V2 profile (v2-5 AIT25V2) SHA-256 parity: %s (down=%s up=%s)\n",
           v2_ok ? "PASS" : "FAIL", v2p_dn.substr(0, 16).c_str(), v2p_up.substr(0, 16).c_str());
    if (!v2_ok) fail++;

    // 4. Resumable checkpoint + digest sidecar verification: delete b1, re-run, verify b3 untouched + b1 bit-exact
    const auto mtime_b3_before = fs::last_write_time(out_pipe / "layer_03.down.b3.bin");
    fs::remove(out_pipe / "layer_03.down.b1.bin");
    fs::remove(out_pipe / "layer_03.down.b1.bin.sha256");
    const int rc_res = run_cli_cmd_with_env(make_cmd(plan_p, out_pipe), { {"AMP_NANO_PIPE", "1"}, {"AMP_ENC_BATCH", ""}, {"AMP_ENC_CTX", ""} });
    const auto mtime_b3_after = fs::last_write_time(out_pipe / "layer_03.down.b3.bin");
    const std::string res_b1_sha = sha256_file_hex(out_pipe / "layer_03.down.b1.bin");
    const std::string ser_b1_sha = sha256_file_hex(out_ser / "layer_03.down.b1.bin");
    const bool resume_ok = (rc_res == 0 && mtime_b3_before == mtime_b3_after && res_b1_sha == ser_b1_sha &&
                            fs::exists(out_pipe / "layer_03.down.b1.bin.sha256"));
    printf("  Resumable checkpoint + sidecar test: %s (rc=%d b3_untouched=%d b1_sha_match=%d)\n",
           resume_ok ? "PASS" : "FAIL", rc_res, (int) (mtime_b3_before == mtime_b3_after), (int) (res_b1_sha == ser_b1_sha));
    if (!resume_ok) fail++;

    // 5. Kill switches on a fast 4-expert plan (AMP_ENC_BATCH=1 and AMP_ENC_CTX=0)
    const fs::path plan_small = work / "plan_small.tsv";
    {
        std::ofstream ofs(plan_small);
        ofs << "# tier_profile: legacy5\n3 up";
        for (int e = 0; e < E_NANO; ++e) ofs << " 0";
        ofs << "\n3 down";
        for (int e = 0; e < E_NANO; ++e) ofs << " " << (e < 4 ? 3 : 0);
        ofs << "\n";
    }
    const fs::path out_sm_ser = work / "out_sm_ser";
    const int rc_sm_ser = run_cli_cmd_with_env(make_cmd(plan_small, out_sm_ser), { {"AMP_NANO_PIPE", "0"}, {"AMP_ENC_BATCH", ""}, {"AMP_ENC_CTX", ""} });
    const int rc_kb     = run_cli_cmd_with_env(make_cmd(plan_small, out_kb),     { {"AMP_NANO_PIPE", ""},  {"AMP_ENC_BATCH", "1"}, {"AMP_ENC_CTX", ""} });
    const int rc_kc     = run_cli_cmd_with_env(make_cmd(plan_small, out_kc),     { {"AMP_NANO_PIPE", ""},  {"AMP_ENC_BATCH", ""},  {"AMP_ENC_CTX", "0"} });
    const std::string sha_sm_ser = sha256_file_hex(out_sm_ser / "layer_03.down.b3.bin");
    const std::string sha_kb     = sha256_file_hex(out_kb / "layer_03.down.b3.bin");
    const std::string sha_kc     = sha256_file_hex(out_kc / "layer_03.down.b3.bin");
    const bool ks_ok = (rc_sm_ser == 0 && rc_kb == 0 && rc_kc == 0 && sha_sm_ser == sha_kb && sha_sm_ser == sha_kc);
    printf("  Kill-switch SHA-256 test (AMP_ENC_BATCH=1 & AMP_ENC_CTX=0): %s (kb_match=%d kc_match=%d)\n",
           ks_ok ? "PASS" : "FAIL", (int) (sha_sm_ser == sha_kb), (int) (sha_sm_ser == sha_kc));
    if (!ks_ok) fail++;

    // 6. Negative CLI safety tests (P1-1 changed env on resume, P1-2 wrong-model cal/YAQA, P1-3 missing whole MoE layer)
    {
        // 6a: Changed byte-affecting env flag (AMP_AITVL_SHIFTED_BEAM=0) on resume -> MUST fail rc=2
        const int rc_env = run_cli_cmd_with_env(make_cmd(plan_small, out_sm_ser), { {"AMP_AITVL_SHIFTED_BEAM", "0"} });

        // 6b: Wrong-model calibration & wrong-model YAQA -> MUST fail rc=2
        std::array<uint8_t, 32> wrong_sha = gguf_sha;
        wrong_sha[0] ^= 0xFFu;
        const fs::path bad_cal_p  = work / "wrong_model.ampcal";
        const fs::path bad_yaqa_p = work / "wrong_model.ampyaqa";
        write_synthetic_nano_cal(bad_cal_p, wrong_sha, gguf_sz);
        write_synthetic_yaqa_v5(bad_yaqa_p, "blk.3.ffn_down_exps.weight", 768, 4096, E_NANO, 0x9003, wrong_sha, gguf_sz);
        std::ostringstream ss_badcal, ss_badyaqa;
        ss_badcal << quote_arg(bin_path.string()) << " -m " << quote_arg(gguf_p.string())
                  << " --cal " << quote_arg(bad_cal_p.string()) << " --yaqa " << quote_arg(yaqa_p.string())
                  << " --plan-tsv " << quote_arg(plan_small.string()) << " --out-dir " << quote_arg((work / "out_badcal").string())
                  << " --layers 3:3";
        ss_badyaqa << quote_arg(bin_path.string()) << " -m " << quote_arg(gguf_p.string())
                   << " --cal " << quote_arg(cal_p.string()) << " --yaqa " << quote_arg(bad_yaqa_p.string())
                   << " --plan-tsv " << quote_arg(plan_small.string()) << " --out-dir " << quote_arg((work / "out_badyaqa").string())
                   << " --layers 3:3";
        const int rc_badcal  = run_cli_cmd_with_env(ss_badcal.str(),  {});
        const int rc_badyaqa = run_cli_cmd_with_env(ss_badyaqa.str(), {});

        // 6c: Plan TSV missing entire MoE layer 3 that exists in GGUF (has only layer 4) -> MUST fail rc=2
        const fs::path plan_missing_l3 = work / "plan_missing_l3.tsv";
        {
            std::ofstream ofs(plan_missing_l3);
            ofs << "# tier_profile: legacy5\n4 up";
            for (int e = 0; e < E_NANO; ++e) ofs << " 0";
            ofs << "\n4 down";
            for (int e = 0; e < E_NANO; ++e) ofs << " 0";
            ofs << "\n";
        }
        std::ostringstream ss_miss;
        ss_miss << quote_arg(bin_path.string()) << " -m " << quote_arg(gguf_p.string())
                << " --cal " << quote_arg(cal_p.string()) << " --yaqa " << quote_arg(yaqa_p.string())
                << " --plan-tsv " << quote_arg(plan_missing_l3.string()) << " --out-dir " << quote_arg((work / "out_miss").string())
                << " --layers 3:4";
        const int rc_miss = run_cli_cmd_with_env(ss_miss.str(), {});
        const bool neg_ok = (rc_env == 2 && rc_badcal == 2 && rc_badyaqa == 2 && rc_miss == 2 &&
                             !fs::exists(work / "out_badcal" / "encoder_identity.txt") &&
                             !fs::exists(work / "out_miss"   / "encoder_identity.txt"));
        printf("  Negative CLI guards (env_resume=%d bad_cal=%d bad_yaqa=%d missing_layer=%d): %s\n",
               rc_env, rc_badcal, rc_badyaqa, rc_miss, neg_ok ? "PASS" : "FAIL");
        if (!neg_ok) fail++;
    }

    fs::remove_all(work);
    return fail;
}

static int test_gpu_retries_vram_and_ait175v() {
    printf("\n=== [G2+G3] Real GPU AIT5V Two-Sided Retry, Short-Anchor U_O, VRAM Leak & AIT175V Scale-Ratio ===\n");
    int fail = 0;

    // G2a: Real GPU two-sided AIT5V rc=-31 needs_retry fallback -> bit-exact vs ai4_v3_cuda_encode_tensor_twosided
    {
        const ggml_type gtype = GGML_TYPE_AIT5V_U2_512;
        const int64_t M = 32, K = 512;
        const size_t mb = mat_bytes_for_type(gtype, M, K);
        ai4_v3_hess_plan cplan{};
        make_diag_plan_u(K, gtype, 0x5101, cplan);
        ai4_v3_row_hess_plan rplan{};
        make_row_plan_u(M, 16, 0x5102, rplan);

        std::vector<float> W((size_t) M * (size_t) K);
        fill_normal_f32(W.data(), W.size(), 0x5103);
        std::vector<uint8_t> ref_dst(mb, 0);
        ai4_v3_encode_opts opts{};
        opts.use_ldlq = true;
        const int rref = ai4_v3_cuda_encode_tensor_twosided(gtype, W.data(), M, K, &cplan, &rplan, nullptr, opts, ref_dst.data(), mb, nullptr);

        std::vector<NanoPreparedExpert> items(1);
        std::vector<uint8_t> got_dst(mb, 0);
        items[0].expert_id = 0;
        items[0].W_ptr = W.data();
        items[0].dst_ptr = got_dst.data();
        items[0].dst_nbytes = mb;
        items[0].shared_col_plan = &cplan;
        items[0].row_plan = &rplan;
        items[0].opts = opts;

        NanoPipeStats st{};
        std::string err;
        const int rgot = nano_encode_slot_grouped(nullptr, nano_make_default_backend(), gtype, M, K, 16, items, 1, st, err);
        const bool ok = (rref == 0 && rgot == 0 && st.n_retries == 1 &&
                         nano_validate_expert_data(gtype, got_dst.data(), mb, K) &&
                         std::memcmp(ref_dst.data(), got_dst.data(), mb) == 0);
        printf("  [G2a] Real GPU two-sided AIT5V rc=-31 retry fallback: %s (rref=%d rgot=%d retries=%lld exact=%d)\n",
               ok ? "PASS" : "FAIL", rref, rgot, (long long) st.n_retries,
               (int) (std::memcmp(ref_dst.data(), got_dst.data(), mb) == 0));
        if (!ok) fail++;
    }

    // G2b: Real GPU short-anchor U_O rc=3 error propagation
    {
        const ggml_type gtype = GGML_TYPE_AIT25V;
        const int64_t M = 32, K = 256;
        const size_t mb = mat_bytes_for_type(gtype, M, K);
        ai4_v3_hess_plan cplan{};
        make_diag_plan_u(K, gtype, 0x5201, cplan);
        ai4_v3_row_hess_plan bad_rp{};
        bad_rp.M = M; bad_rp.br = 16; bad_rp.U_O.assign(16, 1.0f);
        ai4_v3_row_hess_plan ok_rp{};
        make_row_plan_u(M, 16, 0x5202, ok_rp);

        std::vector<float> W0((size_t) M * (size_t) K), W1((size_t) M * (size_t) K);
        fill_normal_f32(W0.data(), W0.size(), 0x5203);
        fill_normal_f32(W1.data(), W1.size(), 0x5204);
        std::vector<uint8_t> d0(mb, 0), d1(mb, 0);
        std::vector<NanoPreparedExpert> items(2);
        items[0].expert_id = 0; items[0].W_ptr = W0.data(); items[0].dst_ptr = d0.data(); items[0].dst_nbytes = mb;
        items[0].shared_col_plan = &cplan; items[0].row_plan = &bad_rp; items[0].opts.use_ldlq = true;
        items[1].expert_id = 1; items[1].W_ptr = W1.data(); items[1].dst_ptr = d1.data(); items[1].dst_nbytes = mb;
        items[1].shared_col_plan = &cplan; items[1].row_plan = &ok_rp;  items[1].opts.use_ldlq = true;

        NanoPipeStats st{};
        std::string err;
        const int rc = nano_encode_slot_grouped(nullptr, nano_make_default_backend(), gtype, M, K, 32, items, 2, st, err);
        const bool ok = (rc == 3 && items[0].enc_rc == 3 && items[1].enc_rc == 0 &&
                         nano_validate_expert_data(gtype, d1.data(), mb, K));
        printf("  [G2b] Real GPU short-anchor U_O rc=3 isolation: %s (rc=%d item0_rc=%d item1_rc=%d)\n",
               ok ? "PASS" : "FAIL", rc, items[0].enc_rc, items[1].enc_rc);
        if (!ok) fail++;
    }

    // G2c: Steady-state VRAM leak check (3 rounds of 32 Nano down experts -> 0.0 MiB leak)
    {
        const fs::path tmp = fs::temp_directory_path() / "test_nano_pipe_vram";
        fs::remove_all(tmp);
        fs::create_directories(tmp);
        const ggml_type gtype = GGML_TYPE_AIT25V;
        const int64_t M = 768, K = 4096;
        const size_t mb = mat_bytes_for_type(gtype, M, K);
        ai4_v3_row_hess_plan rplan{};
        make_row_plan_u(M, 16, 0x5301, rplan);
        ai4_v3_hess_plan cplan{};
        make_diag_plan_u(K, gtype, 0x5302, cplan);
        std::vector<float> W_base((size_t) M * (size_t) K);
        fill_normal_f32(W_base.data(), W_base.size(), 0x5303);

        NanoThreeSlotPipeline pipe(4, 2);
        size_t free_after_r1 = 0, free_after_r3 = 0, total_vram = 0;
        for (int round = 1; round <= 3; ++round) {
            auto job = std::make_shared<NanoBucketJob>();
            job->bucket_id = 3; job->fmt_name = "AIT25V"; job->gtype = gtype; job->M = M; job->K = K; job->mb = mb; job->slot_cap = 32;
            job->role = "down"; job->tname = "blk.03.ffn_down_exps.weight";
            job->dst_path = tmp / ("r" + std::to_string(round) + ".bin");
            job->row_plan = &rplan;
            for (int e = 0; e < 32; ++e) job->es.push_back(e);
            job->prep_fn = [&](size_t, int, NanoPreparedExpert & it, std::string &) -> int {
                std::memcpy(it.W_ptr, W_base.data(), W_base.size() * sizeof(float));
                it.shared_col_plan = &cplan;
                it.opts.use_ldlq = true;
                return 0;
            };
            std::vector<std::shared_ptr<NanoBucketJob>> jobs = { job };
            NanoPipeStats st{}; std::string err;
            const int rc = pipe.run_buckets(jobs, st, err);
            if (rc != 0) { fprintf(stderr, "  FAIL G2c round %d rc=%d err=%s\n", round, rc, err.c_str()); fail++; break; }
            size_t cur_free = 0;
            cudaMemGetInfo(&cur_free, &total_vram);
            if (round == 1) free_after_r1 = cur_free;
            if (round == 3) free_after_r3 = cur_free;
        }
        const double leak_mib = (free_after_r1 > free_after_r3)
            ? ((double) (free_after_r1 - free_after_r3) / (1024.0 * 1024.0))
            : 0.0;
        const bool ok = (leak_mib <= 0.1);
        printf("  [G2c] Steady-state VRAM leak (3x32 Nano down br=16): %s (delta=%.2f MiB, r1_free=%.1f MiB, r3_free=%.1f MiB)\n",
               ok ? "PASS" : "FAIL", leak_mib, (double) free_after_r1 / (1024.0 * 1024.0), (double) free_after_r3 / (1024.0 * 1024.0));
        if (!ok) fail++;
        fs::remove_all(tmp);
    }

    // G3: Direct AIT175V k_ait175v_refit_scales scale-ratio test (B=32, strongly varying per-128-col expert weights, 0 retries)
    {
        ScopedEnv e_exact("AMP_AIT175V_EXACT", "0");
        ScopedEnv e_nohref("AMP_AITVL_NO_HREFINE", "1");
        const ggml_type gtype = GGML_TYPE_AIT175V;
        const int64_t M = 64, K = 1024;
        const int B = 32;
        const size_t mb = mat_bytes_for_type(gtype, M, K);

        std::vector<ai4_v3_hess_plan> cplans((size_t) B);
        std::vector<std::vector<float>> col_ws((size_t) B);
        std::vector<std::vector<float>> Ws((size_t) B, std::vector<float>((size_t) M * (size_t) K));
        std::vector<std::vector<uint8_t>> dsts((size_t) B, std::vector<uint8_t>(mb, 0));

        for (int e = 0; e < B; ++e) {
            std::vector<double> diag((size_t) K, 1.0);
            for (int blk = 0; blk < K / 128; ++blk) {
                const double w = (((e + blk) % 4) == 0) ? 50.0 : ((((e + blk) % 4) == 1) ? 0.05 : 1.0);
                for (int c = 0; c < 128; ++c) diag[(size_t) blk * 128 + c] = w;
            }
            if (!ai4_v3_build_hess_plan_diag_fp64(diag.data(), K, 256, gtype, 0.05, nullptr, cplans[(size_t) e]) ||
                !aitvl_extract_col_weights(&cplans[(size_t) e], K, col_ws[(size_t) e])) {
                fprintf(stderr, "  FAIL G3: plan build failed\n");
                fail++;
            }
            fill_normal_f32(Ws[(size_t) e].data(), Ws[(size_t) e].size(), 0x7100ULL + (uint64_t) e * 53ULL, 0.05f);
        }

        std::vector<NanoPreparedExpert> items((size_t) B);
        for (int e = 0; e < B; ++e) {
            items[(size_t) e].expert_id = e;
            items[(size_t) e].W_ptr = Ws[(size_t) e].data();
            items[(size_t) e].dst_ptr = dsts[(size_t) e].data();
            items[(size_t) e].dst_nbytes = mb;
            items[(size_t) e].shared_col_plan = &cplans[(size_t) e];
            items[(size_t) e].opts.use_ldlq = false;
        }

        AitvlEncCtx * ctx = aitvl_enc_ctx_create();
        NanoPipeStats st{}; std::string err;
        const int rc = nano_encode_slot_grouped(ctx, nano_make_default_backend(), gtype, M, K, B, items, B, st, err);
        aitvl_enc_ctx_destroy(ctx);

        double max_dev = 0.0;
        int checked_rows = 0;
        std::vector<float> x_rot((size_t) M * (size_t) K);
        std::vector<float> q_rot((size_t) AITVL_SLAB_ROWS * (size_t) K);
        for (int e = 0; e < B && rc == 0; ++e) {
            if (!nano_validate_expert_data(gtype, dsts[(size_t) e].data(), mb, K)) { fail++; break; }
            ai4_v3_rotate_matrix_cpu(Ws[(size_t) e].data(), x_rot.data(), M, K, 256);
            for (int64_t g = 0; g < M / AITVL_SLAB_ROWS; ++g) {
                if (!ggml_aitvl_dequantize_slab_rotated(gtype, dsts[(size_t) e].data(), K, g, q_rot.data())) { fail++; break; }
                for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
                    const int64_t rr = g * AITVL_SLAB_ROWS + r;
                    double num = 0.0, den = 0.0;
                    for (int64_t c = 0; c < K; ++c) {
                        const double w = (double) col_ws[(size_t) e][(size_t) c];
                        const double x = (double) x_rot[(size_t) rr * K + c];
                        const double q = (double) q_rot[(size_t) r * K + c];
                        num += w * x * q;
                        den += w * q * q;
                    }
                    if (den > 1e-12) {
                        const double ratio = num / den;
                        max_dev = std::max(max_dev, std::abs(ratio - 1.0));
                        checked_rows++;
                    }
                }
            }
        }
        const bool ok = (rc == 0 && st.n_retries == 0 && checked_rows == B * M && max_dev <= 0.005);
        printf("  [G3] AIT175V B=32 k_ait175v_refit_scales scale-ratio check: %s (rc=%d retries=%lld rows=%d max|ratio-1|=%.6f)\n",
               ok ? "PASS" : "FAIL", rc, (long long) st.n_retries, checked_rows, max_dev);
        if (!ok) fail++;
    }

    aitvl_cuda_release_caches();
    ait5v_cuda_release_caches();
    return fail;
}
#endif // GGML_USE_CUDA

} // namespace

int main(int argc, char ** argv) {
    bool run_cpu = true;
    bool run_gpu = false;
    fs::path bin_path;
    int n_down_b3 = 64;
    int n_down_b1 = 32;
    int n_up_b3   = 16;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cpu-unit") { run_cpu = true; run_gpu = false; }
        else if (a == "--gpu-verify") { run_gpu = true; }
        else if (a == "--bin" && i + 1 < argc) { bin_path = argv[++i]; }
        else if (a == "--n-down-b3" && i + 1 < argc) { n_down_b3 = std::atoi(argv[++i]); }
        else if (a == "--n-down-b1" && i + 1 < argc) { n_down_b1 = std::atoi(argv[++i]); }
        else if (a == "--n-up-b3"   && i + 1 < argc) { n_up_b3   = std::atoi(argv[++i]); }
    }

    int failures = 0;
    if (run_cpu) {
        failures += test_kill_switches();
        failures += test_tier_profiles_and_validation();
        failures += test_pipeline_order_and_retry_storm();
        failures += test_error_cancel_and_short_anchor();
        failures += test_real_small_encode_parity(/*force_cpu=*/!run_gpu);
    }
    if (run_gpu) {
#ifdef GGML_USE_CUDA
        if (bin_path.empty()) {
            std::error_code ec;
            bin_path = amp::amp_self_executable_path(ec).parent_path() / "nano-v3-b5-encode";
        }
        failures += test_gpu_e2e_cli_and_speedup(bin_path, n_down_b3, n_down_b1, n_up_b3);
        failures += test_gpu_retries_vram_and_ait175v();
#else
        (void) bin_path; (void) n_down_b3; (void) n_down_b1; (void) n_up_b3;
        fprintf(stderr, "ERROR: --gpu-verify requested but built without GGML_USE_CUDA\n");
        failures++;
#endif
    }

    printf("\n=== test-nano-v3-b5-pipeline: %s (failures=%d) ===\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
