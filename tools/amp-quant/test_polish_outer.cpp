#include "amp_kl_polish.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

static int g_fails = 0;

#define TCHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_fails; \
    } \
} while (0)

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else   unsetenv(k);
#endif
}

static void test_bucketing_and_env() {
    set_env("AMP_POLISH_EVAL_BATCH", nullptr);
    TCHECK(amp::amp_polish_eval_batch_size() == 4, "default AMP_POLISH_EVAL_BATCH must be 4");
    set_env("AMP_POLISH_EVAL_BATCH", "1");
    TCHECK(amp::amp_polish_eval_batch_size() == 1, "AMP_POLISH_EVAL_BATCH=1 must disable batching");
    set_env("AMP_POLISH_EVAL_BATCH", "8");
    TCHECK(amp::amp_polish_eval_batch_size() == 8, "AMP_POLISH_EVAL_BATCH=8");
    set_env("AMP_POLISH_EVAL_BATCH", "0");
    TCHECK(amp::amp_polish_eval_batch_size() == 1, "AMP_POLISH_EVAL_BATCH=0 clamps to 1");
    set_env("AMP_POLISH_EVAL_BATCH", "99");
    TCHECK(amp::amp_polish_eval_batch_size() == 8, "AMP_POLISH_EVAL_BATCH=99 clamps to 8");
    set_env("AMP_POLISH_EVAL_BATCH", "bad");
    TCHECK(amp::amp_polish_eval_batch_size() == 4, "invalid AMP_POLISH_EVAL_BATCH falls back to 4");
    set_env("AMP_POLISH_EVAL_BATCH", nullptr);

    set_env("AMP_POLISH_TRIAL_REUSE", nullptr);
    TCHECK(amp::amp_polish_trial_reuse_enabled(), "default AMP_POLISH_TRIAL_REUSE must be ON");
    set_env("AMP_POLISH_TRIAL_REUSE", "0");
    TCHECK(!amp::amp_polish_trial_reuse_enabled(), "AMP_POLISH_TRIAL_REUSE=0 must disable");
    set_env("AMP_POLISH_TRIAL_REUSE", "1");
    TCHECK(amp::amp_polish_trial_reuse_enabled(), "AMP_POLISH_TRIAL_REUSE=1 must enable");
    set_env("AMP_POLISH_TRIAL_REUSE", nullptr);

    // Mixed (T, pre) shapes.
    const std::vector<std::pair<int32_t, int32_t>> shapes = {
        { 256,    0 }, // 0
        { 256, 1024 }, // 1
        { 256,    0 }, // 2
        { 512,    0 }, // 3
        { 256,    0 }, // 4
        { 256, 1024 }, // 5
        { 256,    0 }, // 6
        { 256,    0 }, // 7
        { 512,    0 }, // 8
        { 256, 2048 }, // 9
    };

    // max_batch=1 => exact singleton order.
    const auto b1 = amp::amp_polish_bucket_eval_seqs(shapes, 1);
    TCHECK(b1.size() == shapes.size(), "max_batch=1 must produce singleton buckets");
    for (size_t i = 0; i < b1.size(); ++i) {
        TCHECK(b1[i].size() == 1 && b1[i][0] == i, "max_batch=1 must preserve index order");
    }

    // max_batch=4 => equal (T, pre) grouped, capped at 4, never mixed.
    const auto b4 = amp::amp_polish_bucket_eval_seqs(shapes, 4);
    std::vector<uint8_t> seen(shapes.size(), 0);
    for (const auto & chunk : b4) {
        TCHECK(!chunk.empty() && chunk.size() <= 4, "chunk size must be in [1, 4]");
        const auto key = shapes[chunk[0]];
        for (size_t idx : chunk) {
            TCHECK(idx < shapes.size(), "bucket index in range");
            TCHECK(seen[idx] == 0, "no duplicate sequence index across buckets");
            seen[idx] = 1;
            TCHECK(shapes[idx] == key, "mismatched (T, pre) must never be mixed");
        }
    }
    for (size_t i = 0; i < seen.size(); ++i) TCHECK(seen[i] == 1, "all sequences covered");
    // Expected: {0,2,4,6}, {7}, {1,5}, {3,8}, {9}
    TCHECK(b4.size() == 5, "expected 5 buckets for test shape set with max_batch=4");
    if (b4.size() == 5) {
        TCHECK(b4[0] == (std::vector<size_t>{ 0, 2, 4, 6 }), "bucket 0 mismatch");
        TCHECK(b4[1] == (std::vector<size_t>{ 7 }),          "bucket 1 mismatch");
        TCHECK(b4[2] == (std::vector<size_t>{ 1, 5 }),       "bucket 2 mismatch");
        TCHECK(b4[3] == (std::vector<size_t>{ 3, 8 }),       "bucket 3 mismatch");
        TCHECK(b4[4] == (std::vector<size_t>{ 9 }),          "bucket 4 mismatch");
    }

    // Empty input.
    TCHECK(amp::amp_polish_bucket_eval_seqs({}, 4).empty(), "empty shapes -> empty buckets");
    std::printf("[PASS] test_bucketing_and_env\n");
}

static amp::AmpTrialParamHash hash_synth(
        const std::string & tensor_name,
        const std::vector<uint16_t> & d0,
        float scale_delta,
        const std::vector<float> & norm_w) {
    amp::AmpTrialHashBuilder hb;
    hb.feed_string_tag(tensor_name);
    const float mul = std::exp(scale_delta);
    std::vector<uint16_t> rounded(d0.size());
    for (size_t i = 0; i < d0.size(); ++i) {
        rounded[i] = amp::amp_polish_scale_fp16_u16(d0[i], mul);
    }
    hb.feed_u16_slice(rounded.data(), rounded.size());
    hb.feed_string_tag("norm.0");
    hb.feed_f32_bits_slice(norm_w.data(), norm_w.size());
    return hb.finish();
}

static void test_trial_hash_and_trajectory() {
    std::vector<uint16_t> d0 = {
        ggml_fp32_to_fp16(0.125f),
        ggml_fp32_to_fp16(0.500f),
        ggml_fp32_to_fp16(1.000f),
        ggml_fp32_to_fp16(2.000f),
    };
    std::vector<float> norm0 = { 1.0f, 1.1f, 0.9f, -0.0f };
    std::vector<float> norm_p0 = { 1.0f, 1.1f, 0.9f, 0.0f };

    // -0.0f and +0.0f canonicalize identically.
    TCHECK(hash_synth("blk.0.ffn_gate", d0, 0.0f, norm0) == hash_synth("blk.0.ffn_gate", d0, 0.0f, norm_p0),
           "canonical zero hash mismatch");

    // Non-scale param change invalidates hash.
    auto norm_mod = norm_p0;
    norm_mod[1] += 1e-4f;
    TCHECK(hash_synth("blk.0.ffn_gate", d0, 0.0f, norm_p0) != hash_synth("blk.0.ffn_gate", d0, 0.0f, norm_mod),
           "norm change must invalidate hash");

    // Tensor name change invalidates hash (and tag boundary ambiguity prevented).
    TCHECK(hash_synth("blk.0.ffn_gate", d0, 0.0f, norm_p0) != hash_synth("blk.1.ffn_gate", d0, 0.0f, norm_p0),
           "tensor name change must invalidate hash");
    amp::AmpTrialHashBuilder b_ab_c, b_a_bc;
    b_ab_c.feed_string_tag("ab"); b_ab_c.feed_string_tag("c");
    b_a_bc.feed_string_tag("a");  b_a_bc.feed_string_tag("bc");
    TCHECK(b_ab_c.finish() != b_a_bc.finish(), "string tag boundary must prevent collision");

    // Tiny delta below half FP16 ulp produces identical hash to start.
    const auto h_base = hash_synth("blk.0.ffn_gate", d0, 0.0f, norm_p0);
    const auto h_tiny = hash_synth("blk.0.ffn_gate", d0, 1e-5f, norm_p0);
    TCHECK(h_base == h_tiny, "sub-ULP delta must hash equal to base");

    // Larger delta produces distinct hash.
    const auto h_big = hash_synth("blk.0.ffn_gate", d0, 0.01f, norm_p0);
    TCHECK(h_base != h_big, "super-ULP delta must hash distinct from base");

    // Cache unit checks.
    amp::AmpTrialEvalCache cache(true);
    cache.reset(h_base, 1.25);
    double out = 0.0;
    bool is_base = false;
    TCHECK(cache.lookup(h_tiny, out, is_base) && is_base && out == 1.25, "zero-flip must hit base");
    TCHECK(!cache.lookup(h_big, out, is_base), "unseen hash must miss");
    cache.store(h_big, 1.30);
    TCHECK(cache.lookup(h_big, out, is_base) && !is_base && out == 1.30, "repeat hash must hit cached loss");
    TCHECK(cache.base_hits() == 1 && cache.hits() == 1 && cache.misses() == 1, "cache counters mismatch");

    // Simulated multi-step line search trajectory: TRIAL_REUSE=0 vs 1 must produce EXACT same accepted alpha sequence.
    auto run_sim = [&](bool reuse_on, std::vector<double> & accepted_seq, uint64_t & eval_count) {
        accepted_seq.clear();
        eval_count = 0;
        double cur_delta = 0.0;
        std::vector<float> cur_norm = norm_p0;
        auto fake_loss = [&](double d, const std::vector<float> & nw) -> double {
            ++eval_count;
            double v = 0.5;
            for (size_t i = 0; i < d0.size(); ++i) {
                const float s = ggml_fp16_to_fp32(amp::amp_polish_scale_fp16_u16(d0[i], std::exp((float) d)));
                const double diff = (double) s - 1.1 * (double) ggml_fp16_to_fp32(d0[i]);
                v += diff * diff;
            }
            for (size_t i = 0; i < nw.size(); ++i) {
                const double dn = (double) nw[i] - 1.0;
                v += 0.05 * dn * dn;
            }
            return v;
        };
        amp::AmpTrialEvalCache sim_cache(reuse_on);
        for (int step = 0; step < 12; ++step) {
            const double start_d = cur_delta;
            const std::vector<float> start_n = cur_norm;
            const double step_dir_d = (step % 3 == 0) ? 0.0003 : 0.004; // force repeated rounded FP16 sets & zero flips
            const double step_dir_n = (step % 4 == 0) ? 0.0 : -0.02;
            const double base_loss = fake_loss(start_d, start_n);
            if (reuse_on) sim_cache.reset(hash_synth("blk.0.ffn_gate", d0, (float) start_d, start_n), base_loss);

            double acc = 0.0;
            for (double alpha = 1.0; alpha >= 1.0 / 16.0; alpha *= 0.5) {
                const double td = start_d + alpha * step_dir_d;
                std::vector<float> tn = start_n;
                for (float & x : tn) x = (float) (x + alpha * step_dir_n);
                double after = -1.0;
                if (reuse_on) {
                    const auto th = hash_synth("blk.0.ffn_gate", d0, (float) td, tn);
                    bool ib = false;
                    if (!sim_cache.lookup(th, after, ib)) {
                        after = fake_loss(td, tn);
                        sim_cache.store(th, after);
                    }
                } else {
                    after = fake_loss(td, tn);
                }
                if (after >= 0.0 && after < base_loss) {
                    acc = alpha;
                    cur_delta = td;
                    cur_norm = tn;
                    break;
                }
            }
            accepted_seq.push_back(acc);
        }
    };
    std::vector<double> seq_off, seq_on;
    uint64_t evals_off = 0, evals_on = 0;
    run_sim(false, seq_off, evals_off);
    run_sim(true,  seq_on,  evals_on);
    TCHECK(seq_off == seq_on, "accepted alpha sequence must be identical with TRIAL_REUSE=0 vs 1");
    TCHECK(evals_on < evals_off, "TRIAL_REUSE=1 must execute strictly fewer forward loss evaluations");
    std::printf("[PASS] test_trial_hash_and_trajectory (evals off=%llu on=%llu)\n",
                (unsigned long long) evals_off, (unsigned long long) evals_on);

    // F16-norm-only trajectory check: sub-ULP F16 norm changes must be detected
    // as encoded-byte no-ops identically in BOTH reuse=0 and reuse=1 so trust trajectories match.
    auto hash_f16_norm = [&](const std::vector<float> & nw) -> amp::AmpTrialParamHash {
        amp::AmpTrialHashBuilder hb;
        hb.feed_string_tag("blk.0.attn_norm.weight");
        std::vector<uint16_t> enc(nw.size());
        for (size_t i = 0; i < nw.size(); ++i) enc[i] = ggml_fp32_to_fp16(nw[i]);
        hb.feed_u16_slice(enc.data(), enc.size());
        return hb.finish();
    };
    auto run_f16_norm_sim = [&](bool reuse_on, std::vector<double> & acc_seq, std::vector<double> & trust_seq, uint64_t & evals) {
        acc_seq.clear();
        trust_seq.clear();
        evals = 0;
        std::vector<float> nw = { 1.0f, 1.0f, 1.0f, 1.0f };
        amp::AmpPolishTrustState tr;
        amp::AmpTrialEvalCache c(reuse_on);
        auto loss_fn = [&](const std::vector<float> & w) -> double {
            ++evals;
            double s = 0.2;
            for (float x : w) {
                const double v = (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)) - 1.05;
                s += v * v;
            }
            return s;
        };
        for (int step = 0; step < 8; ++step) {
            const float step_dir = (step % 2 == 0) ? 1e-4f : 6e-4f; // step even: sub-ULP in F16!
            const double base_loss = loss_fn(nw);
            const auto base_h = hash_f16_norm(nw);
            if (reuse_on) c.reset(base_h, base_loss);
            double acc = 0.0;
            int total = 0, skipped = 0;
            for (double alpha = tr.trust; alpha >= tr.trust / 16.0; alpha *= 0.5) {
                ++total;
                std::vector<float> tw = nw;
                for (float & x : tw) x += (float) (alpha * step_dir);
                const auto th = hash_f16_norm(tw);
                if (th == base_h) { ++skipped; continue; } // unified encoded-byte no-op check
                double after = -1.0;
                if (reuse_on) {
                    bool ib = false;
                    if (!c.lookup(th, after, ib)) {
                        after = loss_fn(tw);
                        c.store(th, after);
                    }
                } else {
                    after = loss_fn(tw);
                }
                if (after >= 0.0 && after < base_loss) { acc = alpha; nw = tw; break; }
            }
            if (!(total > 0 && skipped == total)) tr.on_train_step(acc);
            acc_seq.push_back(acc);
            trust_seq.push_back(tr.trust);
        }
    };
    std::vector<double> f16_acc_off, f16_acc_on, f16_tr_off, f16_tr_on;
    uint64_t f16_ev_off = 0, f16_ev_on = 0;
    run_f16_norm_sim(false, f16_acc_off, f16_tr_off, f16_ev_off);
    run_f16_norm_sim(true,  f16_acc_on,  f16_tr_on,  f16_ev_on);
    TCHECK(f16_acc_off == f16_acc_on, "F16-norm accepted alpha trajectory mismatch (reuse=0 vs 1)");
    TCHECK(f16_tr_off  == f16_tr_on,  "F16-norm trust trajectory mismatch (reuse=0 vs 1)");
    TCHECK(f16_ev_on <= f16_ev_off,   "F16-norm reuse=1 must not run more evals than reuse=0");
    std::printf("[PASS] test_f16_norm_noop_trajectory (evals off=%llu on=%llu)\n",
                (unsigned long long) f16_ev_off, (unsigned long long) f16_ev_on);
}

static uint32_t ref_scale_fp32_bits(uint32_t f_raw, float mul) {
    float v;
    std::memcpy(&v, &f_raw, sizeof(v));
    if (!std::isfinite(v) || v == 0.0f) return f_raw;
    float nv = v * mul;
    if (!std::isfinite(nv)) nv = v;
    uint32_t out;
    std::memcpy(&out, &nv, sizeof(out));
    return out;
}

static size_t ref_hdr_offset(int hdr_kind, int64_t g, int64_t sp, size_t slab_b, size_t blk_b, size_t tail_off) {
    if (hdr_kind >= 3) return (size_t) g * slab_b + tail_off;
    const size_t d_off = (hdr_kind == 1 && ((sp & 1) == 0)) ? 1664u : 0u;
    return (size_t) g * slab_b + (size_t) sp * blk_b + d_off;
}

static void ref_patch_slab_by_slab(
        int hdr_kind, int64_t n_slabs, int64_t n_sp, size_t slab_b, size_t blk_b, size_t tail_off,
        const uint16_t * d0_u16, const uint32_t * d0_f32_bits, const float * mul, uint8_t * dst) {
    if (hdr_kind == 4) {
        const size_t seg_u16 = (size_t) (16 * n_sp);
        for (int64_t g = 0; g < n_slabs; ++g) {
            const uint16_t * d0 = d0_u16 + (size_t) g * seg_u16;
            uint16_t * dh = reinterpret_cast<uint16_t *>(dst + ref_hdr_offset(hdr_kind, g, 0, slab_b, blk_b, tail_off));
            for (int r = 0; r < 16; ++r) {
                const float rm = mul[(size_t) (g * 16 + r)];
                for (int64_t s = 0; s < n_sp; ++s) {
                    dh[(size_t) (r * n_sp + s)] = amp::amp_polish_scale_fp16_u16(d0[(size_t) (r * n_sp + s)], rm);
                }
            }
        }
    } else if (hdr_kind == 5) {
        for (int64_t g = 0; g < n_slabs; ++g) {
            const uint32_t * d0 = d0_f32_bits + (size_t) g * 16u;
            uint32_t * df = reinterpret_cast<uint32_t *>(dst + ref_hdr_offset(hdr_kind, g, 0, slab_b, blk_b, tail_off));
            for (int r = 0; r < 16; ++r) df[r] = ref_scale_fp32_bits(d0[r], mul[(size_t) (g * 16 + r)]);
        }
    } else {
        for (int64_t g = 0; g < n_slabs; ++g) {
            for (int64_t s = 0; s < n_sp; ++s) {
                const uint16_t * d0 = d0_u16 + (size_t) ((g * n_sp + s) * 16);
                uint8_t * ptr = dst + ref_hdr_offset(hdr_kind, g, s, slab_b, blk_b, tail_off);
                if (hdr_kind == 2) {
                    uint32_t * ds = reinterpret_cast<uint32_t *>(ptr);
                    for (int r = 0; r < 16; ++r) {
                        ds[r] = (ds[r] & 0xFFFF0000u) | (uint32_t) amp::amp_polish_scale_fp16_u16(d0[r], mul[(size_t) (g * 16 + r)]);
                    }
                } else {
                    uint16_t * dh = reinterpret_cast<uint16_t *>(ptr);
                    for (int r = 0; r < 16; ++r) dh[r] = amp::amp_polish_scale_fp16_u16(d0[r], mul[(size_t) (g * 16 + r)]);
                }
            }
        }
    }
}

static void test_batched_scale_patch_byte_identity() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> mul_dist(0.75f, 1.30f);
    std::uniform_real_distribution<float> val_dist(0.01f, 3.0f);

    struct Case { int hk; int64_t n_slabs; int64_t n_sp; size_t blk_b; size_t tail_off; size_t slab_b; };
    const std::vector<Case> cases = {
        { 0, 4, 3,  288,    0,  864 }, // standard header
        { 1, 4, 4, 1696,    0, 6784 }, // AI65NL alternating header offset
        { 2, 3, 2, 2112,    0, 4224 }, // AI8H preserve high 16 bits
        { 3, 5, 1,    0,  512,  544 }, // Vernier FP16 tail[16]
        { 4, 4, 3,    0,  640,  736 }, // AIT25V row-major tail[16][n_sp]
        { 5, 5, 1,    0,  512,  576 }, // Vernier FP32 tail[16]
    };

    for (const auto & c : cases) {
        const size_t total_b = (size_t) c.n_slabs * c.slab_b;
        std::vector<uint8_t> base(total_b);
        for (size_t i = 0; i < total_b; ++i) base[i] = (uint8_t) (rng() & 0xFFu);

        std::vector<uint16_t> d0_u16;
        std::vector<uint32_t> d0_f32;
        if (c.hk == 5) {
            d0_f32.resize((size_t) (c.n_slabs * 16));
            for (auto & x : d0_f32) {
                float fv = val_dist(rng);
                std::memcpy(&x, &fv, 4);
            }
        } else {
            d0_u16.resize((size_t) (c.n_slabs * c.n_sp * 16));
            for (auto & x : d0_u16) x = ggml_fp32_to_fp16(val_dist(rng));
        }
        std::vector<float> mul1((size_t) (c.n_slabs * 16)), mul2;
        for (auto & m : mul1) m = mul_dist(rng);
        mul2 = mul1;
        // Change only slab 1 (leave slab 0, 2+ unchanged).
        for (int r = 0; r < 16; ++r) mul2[(size_t) (16 + r)] = mul1[(size_t) (16 + r)] * 1.15f;

        auto ref = base;
        auto got = base;
        ref_patch_slab_by_slab(c.hk, c.n_slabs, c.n_sp, c.slab_b, c.blk_b, c.tail_off,
                               d0_u16.data(), d0_f32.data(), mul1.data(), ref.data());
        amp::AmpScalePatchBatch pb1;
        TCHECK(amp::amp_polish_build_scale_patch_batch(
                c.hk, c.n_slabs, c.n_sp, c.slab_b, c.blk_b, c.tail_off,
                d0_u16.data(), d0_f32.data(), mul1.data(), pb1, nullptr),
               "build scale patch batch 1");
        TCHECK(!pb1.empty(), "initial scale patch batch must be non-empty");
        const size_t min_o = pb1.min_offset();
        const size_t max_e = pb1.max_end();
        TCHECK(amp::amp_polish_apply_scale_patch_batch(got.data() + min_o, max_e - min_o, pb1, min_o),
               "apply scale patch batch 1");
        TCHECK(ref == got, "batched scale patch byte-identity mismatch vs slab-by-slab");

        // Unchanged prev_row_mul => empty batch (0 uploads).
        amp::AmpScalePatchBatch pb_same;
        TCHECK(amp::amp_polish_build_scale_patch_batch(
                c.hk, c.n_slabs, c.n_sp, c.slab_b, c.blk_b, c.tail_off,
                d0_u16.data(), d0_f32.data(), mul1.data(), pb_same, mul1.data()),
               "build unchanged scale patch batch");
        TCHECK(pb_same.empty(), "unchanged prev_row_mul must yield 0 patch spans");

        // Incremental patch (only slab 1 changed) => byte-identical to full slab-by-slab mul2.
        ref_patch_slab_by_slab(c.hk, c.n_slabs, c.n_sp, c.slab_b, c.blk_b, c.tail_off,
                               d0_u16.data(), d0_f32.data(), mul2.data(), ref.data());
        amp::AmpScalePatchBatch pb2;
        TCHECK(amp::amp_polish_build_scale_patch_batch(
                c.hk, c.n_slabs, c.n_sp, c.slab_b, c.blk_b, c.tail_off,
                d0_u16.data(), d0_f32.data(), mul2.data(), pb2, mul1.data()),
               "build incremental scale patch batch");
        TCHECK(!pb2.empty(), "incremental patch batch must be non-empty");
        const size_t min2 = pb2.min_offset();
        const size_t max2 = pb2.max_end();
        TCHECK(amp::amp_polish_apply_scale_patch_batch(got.data() + min2, max2 - min2, pb2, min2),
               "apply incremental scale patch batch");
        TCHECK(ref == got, "incremental batched scale patch byte-identity mismatch");
    }
    std::printf("[PASS] test_batched_scale_patch_byte_identity (hdr_kind 0..5)\n");
}

static void test_f32_to_f16_rows() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
    const int64_t n_rows = 16, n_cols = 4096;
    std::vector<float> src((size_t) (n_rows * n_cols));
    for (auto & x : src) x = dist(rng);
    src[0] = 0.0f; src[1] = -0.0f; src[2] = 65504.0f; src[3] = -65504.0f;

    std::vector<uint16_t> ref((size_t) (n_rows * n_cols));
    for (int64_t r = 0; r < n_rows; ++r) {
        ggml_fp32_to_fp16_row(src.data() + r * n_cols, reinterpret_cast<ggml_fp16_t *>(ref.data() + r * n_cols), n_cols);
    }

    std::vector<uint16_t> cpu_out(ref.size(), 0);
    bool used_gpu_cpu = true;
    TCHECK(amp::amp_polish_f32_to_f16_rows(src.data(), cpu_out.data(), n_rows, n_cols, false, &used_gpu_cpu),
           "CPU f32->f16 failed");
    TCHECK(!used_gpu_cpu, "use_gpu=false must not use GPU");
    TCHECK(cpu_out == ref, "CPU f32->f16 mismatch");

    std::vector<uint16_t> auto_out(ref.size(), 0);
    bool used_gpu_auto = false;
    TCHECK(amp::amp_polish_f32_to_f16_rows(src.data(), auto_out.data(), n_rows, n_cols, true, &used_gpu_auto),
           "auto f32->f16 failed");
    TCHECK(auto_out == ref, "auto/GPU f32->f16 bit mismatch vs ggml_fp32_to_fp16_row");
    std::printf("[PASS] test_f32_to_f16_rows (used_gpu=%d)\n", used_gpu_auto ? 1 : 0);
}

int main() {
    test_bucketing_and_env();
    test_trial_hash_and_trajectory();
    test_batched_scale_patch_byte_identity();
    test_f32_to_f16_rows();
    if (g_fails != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_fails);
        return 1;
    }
    std::printf("ALL S11 OUTER-LOOP UNIT TESTS PASSED\n");
    return 0;
}
