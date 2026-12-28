// self-draft (src/llama-selfdraft.h, ggml-selfdraft.h): mask layout, schedule, exact output distribution, the tagged nodes on
// every backend, the CPU spill guard. With a model file also whole rounds on a real decode, against plain decoding.
// usage: test-selfdraft [-m <llama-dense.gguf>] [-ngl N]
// GGML_CUDA_SELFDRAFT_FAST is read once per process, run the test a second time with it set to 0 for the plain nodes

#include "../src/llama-ext.h"
#include "../src/llama-selfdraft.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-selfdraft.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "test-portable-env.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); n_fail++; } } while (0)

//
// 1. mask layout
//

static void test_mask() {
    std::mt19937 rng(1);
    int n_cases = 0;
    for (int d = 1; d <= 12; ++d) {
        for (const auto & s : { llama_solo_schedule::one_pass(d), llama_solo_schedule::two_pass(d) }) {
            const int V = s.n_verify;
            const int D = s.n_draft;
            for (int n_real = V > 0 ? 1 : 0; n_real <= V; ++n_real) {
                for (const int n_prefix : { 0, 1, 31, 100, (int) (rng() % 5000) }) {
                    llama_solo_layout lay;
                    lay.n_verify = V;
                    lay.n_real   = n_real;
                    lay.n_draft  = D;
                    lay.base     = n_prefix;

                    const int n_used = n_prefix + V + D;
                    const int n_kv   = n_used + (int) (rng() % 64);
                    std::vector<uint8_t> ref((size_t) (V + D)*n_kv, 0);
                    for (int row = 0; row < V + D; ++row) {
                        uint8_t * r = ref.data() + (size_t) row*n_kv;
                        std::fill(r, r + n_prefix, 1);
                        if (row < V) {
                            std::fill(r + n_prefix, r + n_prefix + row + 1, 1);
                        } else {
                            std::fill(r + n_prefix,     r + n_prefix + n_real, 1);
                            std::fill(r + n_prefix + V, r + n_prefix + V + D,  1);
                        }
                    }

                    std::vector<ggml_gpu_mask_row> rows;
                    bool ok = true;
                    for (int row = 0; row < V + D; ++row) {
                        rows.push_back(lay.mask_row(row, n_prefix, n_kv));
                        for (int j = 0; j < n_kv; ++j) {
                            const bool want = ref[(size_t) row*n_kv + j] != 0;
                            ok = ok && ggml_gpu_mask_cell_visible(rows.back(), j) == want;
                            ok = ok && (j >= n_used || lay.visible(row, j) == want);
                        }
                        const int logical = V > 0 && row >= V ? n_prefix + 1 + row - V : n_prefix + row;
                        ok = ok && lay.logical(row) == logical;
                    }
                    CHECK(ok, "mask V=%d D=%d n_real=%d prefix=%d n_kv=%d", V, D, n_real, n_prefix, n_kv);

                    std::vector<uint32_t> host(ref.size());
                    ggml_gpu_mask_fill_host_f32(host.data(), rows.data(), V + D, n_kv);
                    ok = true;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        ok = ok && host[i] == (ref[i] ? GGML_GPU_MASK_F32_KEEP : GGML_GPU_MASK_F32_DROP);
                    }
                    CHECK(ok, "mask fill V=%d D=%d n_real=%d prefix=%d n_kv=%d", V, D, n_real, n_prefix, n_kv);
                    n_cases++;
                }
            }
        }
    }
    printf("mask layout: %d cases\n", n_cases);
}

//
// 2. schedule and positions
//

static void test_schedule() {
    for (int d = -1; d <= 80; ++d) {
        const auto s = llama_solo_schedule::one_pass(d);
        const int k = s.n_verify - 1;
        CHECK(k >= 1 && s.n_draft >= 2 && s.rows() <= LLAMA_SELFDRAFT_ROWS_MAX, "one-pass d=%d: %d + %d rows", d, s.n_verify, s.n_draft);
        CHECK(d > LLAMA_SELFDRAFT_DRAFT_DEFAULT || s.rows() == LLAMA_SELFDRAFT_ROWS_DEFAULT, "one-pass d=%d: %d rows, not the 16 row round", d, s.rows());
        const auto t = llama_solo_schedule::two_pass(d);
        CHECK(t.n_verify == 0 && t.n_draft >= 2 && t.rows() <= LLAMA_SELFDRAFT_ROWS_MAX, "two-pass d=%d: %d rows", d, t.rows());

        // after a of k accepted drafts the next proposals start right behind the new last token
        const int base = 1000;
        for (int n_real = 1; n_real <= s.n_verify; ++n_real) {
            for (int a = 0; a < n_real; ++a) {
                const int  pos0 = base + a + 1;
                const auto sl   = llama_solo_next_drafts(base, pos0, n_real, s.n_draft, k);
                CHECK(sl.count == std::min(k, std::max(0, s.n_draft - a - 1)), "d=%d n_real=%d a=%d: %d drafts", d, n_real, a, sl.count);
                CHECK(sl.first >= 0 && sl.first + sl.count <= s.n_draft, "d=%d a=%d: rows %d + %d outside %d", d, a, sl.first, sl.count, s.n_draft);
                llama_solo_layout lay;
                lay.n_verify = s.n_verify;
                lay.n_real   = n_real;
                lay.n_draft  = s.n_draft;
                lay.base     = base;
                CHECK(sl.count == 0 || lay.logical(lay.n_verify + sl.first) == pos0 + 1, "d=%d a=%d: the first draft is not at pos0 + 1", d, a);
            }
            // another position: the same round again, a rollback, a jump behind the verified rows
            for (const int pos0 : { base, base - 1, 0, base + n_real + 1, base + 500 }) {
                CHECK(llama_solo_next_drafts(base, pos0, n_real, s.n_draft, k).count == 0, "stale drafts at pos0=%d", pos0);
            }
        }
        CHECK(llama_solo_next_drafts(base, base + 1, 1, s.n_draft, 0).count == 0, "drafts with n_max = 0");
    }
    const auto s = llama_solo_schedule::one_pass(LLAMA_SELFDRAFT_DRAFT_DEFAULT);
    CHECK(s.n_verify == 6 && s.n_draft == 10, "default schedule %d + %d", s.n_verify, s.n_draft);
    CHECK(llama_solo_next_drafts(100, 106, 6, 10, 5).count == 4, "a fully accepted default round leaves 4 drafts");
    CHECK(llama_solo_next_drafts(INT32_MAX - 20, -1, 6, 10, 5).count == 0, "position overflow");
    printf("schedule: ok\n");
}

//
// 3. exact output distribution
//

// toy target: the logits depend on the last two tokens and the position
static std::vector<float> toy_logits(const std::vector<llama_token> & ctx, int n_vocab) {
    const uint32_t a = (uint32_t) ctx.back();
    const uint32_t b = ctx.size() > 1 ? (uint32_t) ctx[ctx.size() - 2] : 0;
    std::mt19937 rng(a*7919 + b*104729 + (uint32_t) ctx.size()*31);
    std::normal_distribution<float> dist(0.0f, 1.5f);
    std::vector<float> res(n_vocab);
    for (auto & x : res) {
        x = dist(rng);
    }
    return res;
}

static llama_sampler_ptr make_sampler(float temp, uint32_t seed) {
    llama_sampler_ptr smpl(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (temp <= 0.0f) {
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(seed));
    }
    return smpl;
}

static llama_token sample_logits(llama_sampler * smpl, const float * logits, int n_vocab) {
    std::vector<llama_token_data> data(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        data[i] = { i, logits[i], 0.0f };
    }
    llama_token_data_array arr = { data.data(), data.size(), -1, false };
    llama_sampler_apply(smpl, &arr);
    const llama_token id = arr.data[arr.selected].id;
    llama_sampler_accept(smpl, id);
    return id;
}

static void test_distribution() {
    const int n_vocab = 24;
    const int n_gen   = 400;
    const llama_token eos = 3;

    int64_t n_drafted = 0, n_accepted = 0, n_full = 0, n_eos_mid = 0;
    for (const float temp : { 0.0f, 0.7f, 1.0f }) {
        for (uint32_t seed = 1; seed <= 6; ++seed) {
            std::vector<llama_token> ref = { 5, 1 };
            {
                auto smpl = make_sampler(temp, seed);
                while ((int) ref.size() < n_gen) {
                    ref.push_back(sample_logits(smpl.get(), toy_logits(ref, n_vocab).data(), n_vocab));
                }
            }
            for (const int d : { 1, 3, 5, 8 }) {
                const auto s = llama_solo_schedule::one_pass(d);
                auto smpl = make_sampler(temp, seed);
                std::mt19937 rng(seed*17 + d);

                std::vector<llama_token> out = { 5, 1 };
                std::vector<llama_token> next; // what the draft rows of the last round predicted, row j = position base + 1 + j
                int base = -1, n_real = 0;
                while ((int) out.size() < n_gen) {
                    const int  pos0 = (int) out.size() - 1;
                    const auto sl   = base < 0 ? llama_solo_slice{} : llama_solo_next_drafts(base, pos0, n_real, s.n_draft, s.n_verify - 1);
                    std::vector<llama_token> draft(next.begin() + (base < 0 ? 0 : sl.first), next.begin() + (base < 0 ? 0 : sl.first) + sl.count);

                    // the next draft rows, made before the round is verified: right about 3 times in 4
                    std::vector<llama_token> rows(s.n_draft);
                    for (int j = 0; j < s.n_draft; ++j) {
                        const size_t p = (size_t) pos0 + 1 + j;
                        rows[j] = rng() % 4 != 0 && p < ref.size() ? ref[p] : (llama_token) (rng() % n_vocab);
                    }

                    size_t a = 0;
                    for (;; ++a) {
                        const llama_token id = sample_logits(smpl.get(), toy_logits(out, n_vocab).data(), n_vocab);
                        out.push_back(id);
                        if (id == eos && a < draft.size()) {
                            n_eos_mid++;
                        }
                        if (a >= draft.size() || id != draft[a]) {
                            break;
                        }
                    }
                    n_drafted  += (int64_t) draft.size();
                    n_accepted += (int64_t) a;
                    n_full     += !draft.empty() && a == draft.size();

                    next   = std::move(rows);
                    base   = pos0;
                    n_real = (int) draft.size() + 1;
                }
                out.resize(n_gen);
                CHECK(out == ref, "temp %.1f seed %u d=%d: the output differs from plain sampling", temp, seed, d);
            }
        }
    }
    CHECK(n_accepted > 0 && n_accepted < n_drafted && n_full > 0 && n_eos_mid > 0, "the cases were not covered");
    printf("distribution: %lld drafts, %lld accepted, %lld full rounds\n", (long long) n_drafted, (long long) n_accepted, (long long) n_full);
}

//
// 4. tagged nodes against FP64 references
//

// f16 exact values: the CPU backend rounds the activations of an F16 product to f16
static void fill_f16(std::vector<float> & v, float stdev, std::mt19937 & rng) {
    std::normal_distribution<float> dist(0.0f, stdev);
    for (auto & x : v) {
        x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(dist(rng)));
    }
}

static ggml_context_ptr make_ctx() {
    ggml_init_params ip = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    return ggml_context_ptr(ggml_init(ip));
}

// out[rows V..] += scale * W * x[rows V..]. slice: x is a slice of wider rows, as the B products read a stacked A output
static void test_suffix_lora(ggml_backend_t backend, int64_t K, int64_t M, int V, int D, bool fused, bool slice) {
    std::mt19937 rng((uint32_t) (K*31 + M*7 + D + slice));
    const int64_t K_row = slice ? 3*K : K;
    const int64_t K_off = slice ? K : 0;
    const float   scale = 1.375f;

    std::vector<float> w(K*M), x(K_row*(V + D)), y(M*(V + D));
    fill_f16(w, 0.02f, rng);
    fill_f16(x, 1.0f, rng);
    fill_f16(y, 1.0f, rng);
    std::vector<ggml_fp16_t> w16(w.size());
    ggml_fp32_to_fp16_row(w.data(), w16.data(), (int64_t) w.size());

    auto ctx = make_ctx();
    ggml_tensor * tw = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, K, M);
    ggml_tensor * tx = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, K_row, V + D);
    ggml_tensor * ty = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, M, V + D);
    ggml_tensor * mm = ggml_mul_mat(ctx.get(), tw, ggml_view_2d(ctx.get(), tx, K, D, tx->nb[1], V*tx->nb[1] + K_off*tx->nb[0]));
    mm->op_params[GGML_SELFDRAFT_MM_TAG] = GGML_SELFDRAFT_TAG;
    ggml_tensor * acc = ggml_acc_inplace(ctx.get(), ty, mm, ty->nb[1], ty->nb[2], ty->nb[3], V*ty->nb[1]);
    acc->op_params[GGML_SELFDRAFT_ACC_TAG] = GGML_SELFDRAFT_TAG;
    memcpy(&acc->op_params[GGML_SELFDRAFT_ACC_SCALE], &scale, sizeof(scale));

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, acc);
    if (!fused) {
        ggml_build_forward_expand(gf, ggml_dup(ctx.get(), mm)); // a second reader keeps the two nodes apart
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        CHECK(false, "out of memory");
        return;
    }
    ggml_backend_tensor_set(tw, w16.data(), 0, ggml_nbytes(tw));
    ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
    ggml_backend_tensor_set(ty, y.data(), 0, ggml_nbytes(ty));
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "compute failed");

    std::vector<float> got(y.size());
    ggml_backend_tensor_get(acc, got.data(), 0, ggml_nbytes(acc));

    double err = 0.0;
    for (int r = V; r < V + D; ++r) {
        for (int64_t m = 0; m < M; ++m) {
            double sum = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                sum += (double) w[m*K + k]*(double) x[r*K_row + K_off + k];
            }
            const double e = std::fabs((double) y[r*M + m] + (double) scale*sum - (double) got[r*M + m]);
            err = std::max(err, std::isfinite(got[r*M + m]) ? e : 1e30);
        }
    }
    CHECK(err < 1e-3, "%s K=%d M=%d V=%d D=%d fused=%d slice=%d: max_abs_err %.3g", ggml_backend_name(backend), (int) K, (int) M, V, D, fused, slice, err);
    CHECK(memcmp(got.data(), y.data(), (size_t) M*V*sizeof(float)) == 0, "%s K=%d M=%d: the verify rows changed", ggml_backend_name(backend), (int) K, (int) M);
}

static void test_draft_argmax(ggml_backend_t backend, int64_t n_vocab, int32_t skip) {
    const int V = 6;
    const int D = 10;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    std::vector<float> x(n_vocab*(V + D));
    for (auto & v : x) {
        v = dist(rng);
    }
    const uint32_t nan_bits = 0x7FC00000u;
    const float    inf      = std::numeric_limits<float>::infinity();
    const auto row = [&](int d) { return x.data() + (V + d)*n_vocab; };
    // expected ids, -2 = whatever the reference says
    std::vector<int32_t> want(D, -2);
    row(0)[n_vocab - 1] = 50.0f; want[0] = (int32_t) n_vocab - 1;
    row(1)[skip] = 60.0f; row(1)[n_vocab/2] = 50.0f; want[1] = (int32_t) n_vocab/2;                                   // the mask id wins without the skip
    row(2)[17] = 50.0f; row(2)[n_vocab/3] = 50.0f; row(2)[n_vocab - 2] = 50.0f; want[2] = 17;                          // tie
    memcpy(row(3) + 5, &nan_bits, 4); memcpy(row(3) + n_vocab - 1, &nan_bits, 4); row(3)[9] = 50.0f; want[3] = 9;      // NaN
    std::fill(row(4), row(4) + n_vocab, -inf); want[4] = skip == 0 ? 1 : 0;
    for (int64_t i = 0; i < n_vocab; ++i) { memcpy(row(5) + i, &nan_bits, 4); } want[5] = -1;
    std::fill(row(6), row(6) + n_vocab, 1.0f); want[6] = skip == 0 ? 1 : 0;
    row(7)[n_vocab/2 + 1] = inf; want[7] = (int32_t) n_vocab/2 + 1;

    auto ctx = make_ctx();
    ggml_tensor * tx  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_vocab, V + D);
    ggml_tensor * ids = ggml_argmax(ctx.get(), ggml_view_2d(ctx.get(), tx, n_vocab, D, tx->nb[1], V*tx->nb[1]));
    ids->op_params[GGML_SELFDRAFT_ARGMAX_TAG]  = GGML_SELFDRAFT_TAG;
    ids->op_params[GGML_SELFDRAFT_ARGMAX_SKIP] = skip;
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, ids);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        CHECK(false, "out of memory");
        return;
    }
    ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "compute failed");
    std::vector<int32_t> got(D);
    ggml_backend_tensor_get(ids, got.data(), 0, ggml_nbytes(ids));
    for (int d = 0; d < D; ++d) {
        const int32_t ref = ggml_selfdraft_argmax_row(row(d), n_vocab, skip);
        CHECK(want[d] == -2 || ref == want[d], "argmax reference row %d: %d, expected %d", d, ref, want[d]);
        CHECK(got[d] == ref, "%s argmax n_vocab=%d skip=%d row %d: %d, expected %d", ggml_backend_name(backend), (int) n_vocab, skip, d, got[d], ref);
    }
}

static void test_nodes() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const bool cpu  = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        const bool cuda = strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0;
        if (!cpu && !cuda) {
            continue; // the other backends never see a tagged node
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        if (!backend) {
            printf("%s: no backend, skipped\n", ggml_backend_dev_name(dev));
            continue;
        }
        const int64_t shapes[][2] = { { 6656, 64 }, { 6656, 192 }, { 4096, 64 }, { 512, 48 }, { 64, 256 }, { 64, 4096 }, { 64, 6656 }, { 16, 1024 }, { 48, 512 } };
        for (const auto & s : shapes) {
            for (const int D : { 1, 4, 10, 16, 32 }) {
                test_suffix_lora(backend.get(), s[0], s[1], 6, D, true, false);
            }
            test_suffix_lora(backend.get(), s[0], s[1], 0, 6, true, false);
            test_suffix_lora(backend.get(), s[0], s[1], 6, 10, false, false);
            if (s[0] <= 64 && !cpu) {
                test_suffix_lora(backend.get(), s[0], s[1], 6, 10, true, true);
            }
        }
        for (const int64_t n_vocab : { 1000, 32000, 202752 }) {
            for (const int32_t skip : { 0, 201, (int32_t) n_vocab - 5 }) {
                test_draft_argmax(backend.get(), n_vocab, skip);
            }
        }
        printf("tagged nodes: %s done\n", ggml_backend_name(backend.get()));
    }
}

//
// 5. CPU spill guard
//

static void test_guard() {
    const uint64_t gib = 1ull << 30;
    CHECK(!llama_solo_target_spilled(-1, 52, 0, 9*gib), "all layers on the GPU");
    CHECK(!llama_solo_target_spilled(99, 52, 0, 9*gib), "-ngl 99");
    CHECK(!llama_solo_target_spilled(52, 52, gib/2, 9*gib), "only small tensors on the host");
    CHECK( llama_solo_target_spilled(51, 52, 0, 9*gib), "one layer on the CPU");
    CHECK( llama_solo_target_spilled(0, 52, 9*gib, 9*gib), "-ngl 0");
    CHECK( llama_solo_target_spilled(-1, 52, 4*gib, 9*gib), "tensor overrides keep 4 of 9 GiB on the host");
    CHECK(!llama_solo_target_spilled(-1, 52, 0, 0), "no weights");
    printf("spill guard: ok\n");
}

//
// 6. whole rounds on a real decode
//

struct test_model {
    llama_model_ptr   model;
    int32_t           n_vocab = 0;
    int32_t           mask    = 0;
    ggml_type         kv_type = GGML_TYPE_F16;
};

// kernels of a GPU round differently for one row and for 16
static double logits_tol() {
    return llama_supports_gpu_offload() ? 2e-3 : 1e-4;
}

// the logits of every row of the last decode, also of the draft rows that never reach the API
static std::vector<float> g_logits;

static bool capture_logits(ggml_tensor * t, bool ask, void *) {
    const bool is_logits = strcmp(t->name, "result_output") == 0;
    if (is_logits && !ask) {
        g_logits.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, g_logits.data(), 0, ggml_nbytes(t));
    }
    return is_logits || !ask;
}

static llama_context_ptr new_context(const test_model & tm) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx           = 512;
    p.n_batch         = 64;
    p.n_ubatch        = 64;
    p.n_seq_max       = 1;
    p.type_k          = tm.kv_type;
    p.type_v          = tm.kv_type;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.n_threads       = 2;
    p.n_threads_batch = 2;
    p.no_perf         = true;
    p.cb_eval         = capture_logits;
    return llama_context_ptr(llama_init_from_model(tm.model.get(), p));
}

static bool decode_rows(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i]     = toks[i];
        b.pos[i]       = pos0 + (llama_pos) i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = true;
    }
    b.n_tokens = (int32_t) toks.size();
    const int ret = llama_decode(ctx, b);
    llama_batch_free(b);
    return ret == 0;
}

// a random LoRA on the attention weights of the model file
static bool write_adapter(const std::string & path_model, const std::string & path_out, int32_t mask) {
    ggml_context * meta_raw = nullptr;
    gguf_context_ptr model(gguf_init_from_file(path_model.c_str(), { true, &meta_raw }));
    ggml_context_ptr meta(meta_raw);
    if (!model) {
        return false;
    }
    const int rank = 16;
    ggml_context_ptr ctx(ggml_init({ (size_t) 64*1024*1024, nullptr, false }));
    gguf_context_ptr out(gguf_init_empty());
    gguf_set_val_str(out.get(), "general.type", "adapter");
    gguf_set_val_str(out.get(), "general.architecture", gguf_get_val_str(model.get(), gguf_find_key(model.get(), "general.architecture")));
    gguf_set_val_str(out.get(), "adapter.type", "lora");
    gguf_set_val_f32(out.get(), "adapter.lora.alpha", 32.0f);
    gguf_set_val_u32(out.get(), "adapter.selfdraft.mask_token_id", (uint32_t) mask);
    gguf_set_val_u32(out.get(), "adapter.selfdraft.width", 12);
    gguf_set_val_str(out.get(), "adapter.selfdraft.mode", "onepass");
    gguf_set_val_u32(out.get(), "adapter.selfdraft.rank", rank);

    std::mt19937 rng(3);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    int n = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(meta.get()); t; t = ggml_get_next_tensor(meta.get(), t)) {
        const std::string name = t->name;
        if (name.find(".attn_q.weight") == std::string::npos && name.find(".attn_k.weight") == std::string::npos &&
                name.find(".attn_v.weight") == std::string::npos && name.find(".attn_output.weight") == std::string::npos) {
            continue;
        }
        ggml_tensor * ab[2] = {
            ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, t->ne[0], rank),
            ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, rank, t->ne[1]),
        };
        for (int i = 0; i < 2; ++i) {
            ggml_format_name(ab[i], "%s.lora_%c", name.c_str(), 'a' + i);
            for (int64_t j = 0; j < ggml_nelements(ab[i]); ++j) {
                ((ggml_fp16_t *) ab[i]->data)[j] = ggml_fp32_to_fp16(dist(rng));
            }
            gguf_add_tensor(out.get(), ab[i]);
        }
        n++;
    }
    return n > 0 && gguf_write_to_file(out.get(), path_out.c_str(), false);
}

// plain decoding: tokens and the logits each was sampled from
static std::vector<llama_token> generate_plain(const test_model & tm, const std::vector<llama_token> & prompt, float temp, uint32_t seed, int n_gen,
        std::vector<std::vector<float>> & logits) {
    auto ctx  = new_context(tm);
    auto smpl = make_sampler(temp, seed);
    std::vector<llama_token> out;
    CHECK(ctx && decode_rows(ctx.get(), prompt, 0), "prompt decode failed");
    for (int i = 0; i < n_gen; ++i) {
        const float * l = llama_get_logits_ith(ctx.get(), -1);
        logits.emplace_back(l, l + tm.n_vocab);
        out.push_back(sample_logits(smpl.get(), l, tm.n_vocab));
        CHECK(decode_rows(ctx.get(), { out.back() }, (llama_pos) (prompt.size() + i)), "decode failed");
    }
    return out;
}

// logits of the draft rows of a round without real drafts, from ordinary decodes: the prefix without the LoRA, then the
// mask rows with the LoRA and no causal mask
static std::vector<float> reference_logits(const test_model & tm, llama_adapter_lora * lora, const std::vector<llama_token> & prompt,
        llama_token id_last, bool two_pass, int n_draft) {
    auto ctx = new_context(tm);
    std::vector<llama_token> prefix = prompt;
    std::vector<llama_token> rows(n_draft, tm.mask);
    if (two_pass) {
        rows[0] = id_last;
    } else {
        prefix.push_back(id_last);
    }
    CHECK(ctx && decode_rows(ctx.get(), prefix, 0), "prefix decode failed");
    float scale = 1.0f;
    llama_set_adapters_lora(ctx.get(), &lora, 1, &scale);
    llama_set_causal_attn(ctx.get(), false);
    CHECK(decode_rows(ctx.get(), rows, (llama_pos) prefix.size()), "mask row decode failed");
    return g_logits;
}

static void test_rounds(const test_model & tm, llama_adapter_lora * lora, bool two_pass, int d, float temp, uint32_t seed) {
    const int n_gen = 60;
    std::vector<llama_token> prompt;
    for (int i = 0; i < 40; ++i) {
        prompt.push_back((llama_token) ((i*i*7 + 3*i + seed) % (tm.n_vocab - 1)));
    }
    std::vector<std::vector<float>> ref_logits;
    const auto ref = generate_plain(tm, prompt, temp, seed, n_gen, ref_logits);

    auto ctx  = new_context(tm);
    auto smpl = make_sampler(temp, seed);
    const std::string why = llama_selfdraft_init(ctx.get(), lora, d, two_pass);
    CHECK(why.empty(), "init refused: %s", why.c_str());
    if (!why.empty()) {
        return;
    }
    CHECK(decode_rows(ctx.get(), prompt, 0), "prompt decode failed");

    std::vector<llama_token> out;
    out.push_back(sample_logits(smpl.get(), llama_get_logits_ith(ctx.get(), -1), tm.n_vocab));

    std::mt19937 rng(seed + d);
    std::vector<llama_token> draft(d);
    std::vector<float> round_logits; // of the decode that made the drafts
    int    n_rounds = 0, n_drafted = 0, n_full = 0;
    double err = 0.0;
    while ((int) out.size() < n_gen) {
        const llama_pos pos0 = (llama_pos) (prompt.size() + out.size() - 1);
        const int n = llama_selfdraft_draft(ctx.get(), 0, out.back(), pos0, draft.data(), d);
        CHECK(n >= 0 && n <= d, "draft call: %d", n);
        if (two_pass) {
            round_logits = g_logits;
        }

        const auto sched = two_pass ? llama_solo_schedule::two_pass(d) : llama_solo_schedule::one_pass(d);
        if (n_rounds == (two_pass ? 0 : 1)) {
            CHECK(n == (two_pass ? d : std::min(d, sched.n_draft - 1)), "%d drafts", n);
            const auto want = reference_logits(tm, lora, prompt, out[0], two_pass, sched.n_draft);
            CHECK(round_logits.size() == want.size() + (size_t) sched.n_verify*tm.n_vocab, "%zu logits", round_logits.size());
            if (round_logits.size() < want.size()) {
                return;
            }
            const float * got = round_logits.data() + round_logits.size() - want.size();
            double err_draft = 0.0;
            for (size_t i = 0; i < want.size(); ++i) {
                err_draft = std::max(err_draft, (double) std::fabs(got[i] - want[i]));
            }
            CHECK(err_draft < logits_tol(), "%s d=%d: draft logits off by %.3g", two_pass ? "two-pass" : "one-pass", d, err_draft);
            const int first = two_pass ? 1 : (int) out.size() - 1;
            for (int i = 0; i < n; ++i) {
                const int32_t id = ggml_selfdraft_argmax_row(got + (size_t) (first + i)*tm.n_vocab, tm.n_vocab, tm.mask);
                CHECK(draft[i] == id, "%s d=%d: draft %d is %d, expected %d", two_pass ? "two-pass" : "one-pass", d, i, draft[i], id);
            }
        }

        // the LoRA is random, so put in right tokens to get rounds with 0 .. n accepted drafts
        const int n_right = n_rounds % 3 == 0 ? n : (int) (rng() % (n + 1));
        std::vector<llama_token> rows = { out.back() };
        for (int i = 0; i < n; ++i) {
            const size_t p = out.size() + i;
            rows.push_back(i < n_right && p < ref.size() ? ref[p] : draft[i]);
        }
        CHECK(decode_rows(ctx.get(), rows, pos0), "round decode failed");
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == pos0 + n, "scratch cells left in the cache");
        if (!two_pass) {
            round_logits = g_logits;
        }

        int a = 0;
        for (;; ++a) {
            const float * l = llama_get_logits_ith(ctx.get(), a);
            if (l == nullptr) {
                CHECK(false, "no logits for verify row %d", a);
                return;
            }
            for (int i = 0; i < tm.n_vocab && out.size() < ref_logits.size(); ++i) {
                err = std::max(err, (double) std::fabs(l[i] - ref_logits[out.size()][i]));
            }
            out.push_back(sample_logits(smpl.get(), l, tm.n_vocab));
            if (a >= n || out.back() != rows[a + 1]) {
                break;
            }
        }
        n_full += n > 0 && a == n;
        llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos0 + 1 + a, -1);
        n_rounds++;
        n_drafted += n;
    }
    out.resize(n_gen);
    CHECK(out == ref, "%s d=%d temp %.1f seed %u: the output differs from plain decoding", two_pass ? "two-pass" : "one-pass", d, temp, seed);
    CHECK(err < logits_tol(), "%s d=%d: verify logits off by %.3g", two_pass ? "two-pass" : "one-pass", d, err);
    CHECK(n_drafted > 0 && n_full > 0, "%s d=%d: %d drafts, %d full rounds", two_pass ? "two-pass" : "one-pass", d, n_drafted, n_full);
    llama_selfdraft_free(ctx.get());
}

static void test_decode(const std::string & path_model, int n_gpu_layers) {
    const std::string path_lora = (std::filesystem::temp_directory_path() / ("test-selfdraft-" + std::to_string(std::random_device{}()) + ".gguf")).string();

    test_model tm;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    tm.model.reset(llama_model_load_from_file(path_model.c_str(), mp));
    CHECK(tm.model != nullptr, "cannot load %s", path_model.c_str());
    if (!tm.model) {
        return;
    }
    tm.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(tm.model.get()));
    tm.mask    = tm.n_vocab - 1;
    CHECK(write_adapter(path_model, path_lora, tm.mask), "cannot write %s", path_lora.c_str());

    if (n_gpu_layers == 0) {
        llama_adapter_lora_ptr lora(llama_adapter_lora_init(tm.model.get(), path_lora.c_str()));
        auto ctx = new_context(tm);
        CHECK(lora && ctx && !llama_selfdraft_init(ctx.get(), lora.get(), 5, false).empty(), "a target on the CPU was not refused");
        setenv("LLAMA_SELFDRAFT_ALLOW_SPILLED", "1", 1);
    }
    for (const char * stack : { "1", "0" }) {
        setenv("LLAMA_SELFDRAFT_STACK_QKV_A", stack, 1);
        llama_adapter_lora_ptr lora(llama_adapter_lora_init(tm.model.get(), path_lora.c_str()));
        llama_selfdraft_info info;
        CHECK(lora && llama_adapter_selfdraft_info(lora.get(), &info), "the adapter has no self-draft metadata");
        if (!lora) {
            break;
        }
        CHECK(info.mask_token_id == tm.mask && info.width == 12 && info.rank == 16 && info.alpha == 32.0f && info.mode == "onepass", "adapter metadata");
        for (const bool two_pass : { false, true }) {
            for (const int d : { 1, 5, 8 }) {
                test_rounds(tm, lora.get(), two_pass, d, 0.0f, 1);
                test_rounds(tm, lora.get(), two_pass, d, 0.8f, 2);
                test_rounds(tm, lora.get(), two_pass, d, 1.0f, 3);
            }
        }
    }
    std::error_code ec;
    std::filesystem::remove(path_lora, ec);
    printf("rounds on %s: done, fast nodes %s\n", path_model.c_str(), ggml_selfdraft_fast_enabled() ? "on" : "off");
}

int main(int argc, char ** argv) {
    std::string path_model;
    int n_gpu_layers = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "-m") == 0) {
            path_model = argv[i + 1];
        } else if (strcmp(argv[i], "-ngl") == 0) {
            n_gpu_layers = atoi(argv[i + 1]);
        } else {
            fprintf(stderr, "usage: %s [-m model.gguf] [-ngl N]\n", argv[0]);
            return 1;
        }
    }
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    ggml_backend_load_all();

    test_mask();
    test_schedule();
    test_distribution();
    test_nodes();
    test_guard();
    if (!path_model.empty()) {
        test_decode(path_model, n_gpu_layers);
    }
    if (n_fail > 0) {
        printf("test-selfdraft: %d FAILED\n", n_fail);
        return 1;
    }
    printf("test-selfdraft: OK\n");
    return 0;
}
