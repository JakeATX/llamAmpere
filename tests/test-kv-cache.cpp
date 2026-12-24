#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

#include "llama-kv-cells.h"
#include "../src/llama-kv-dryrun.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

// [UPSYNC-P2e] upstream #32380: llama_kv_cells::seq_rm(seq_id, p0, p1) walks the seq_pos index instead of all cells.
// Proof that it leaves the same cell bookkeeping as the old O(n_cells) scan (seq_rm_scan, the LLAMA_BOOKKEEP_KV=0 path).
static void kv_cells_expect_same(const llama_kv_cells & a, const llama_kv_cells & b, int it) {
    bool ok = a.size() == b.size() && a.get_used() == b.get_used() && a.used_max_p1() == b.used_max_p1() &&
              a.get_has_shift() == b.get_has_shift();
    for (uint32_t i = 0; ok && i < a.size(); ++i) {
        ok = a.is_empty(i) == b.is_empty(i) && a.seq_get_all(i) == b.seq_get_all(i) && a.get_shift(i) == b.get_shift(i) &&
             (a.is_empty(i) || a.pos_get(i) == b.pos_get(i));
    }
    for (llama_seq_id s = 0; ok && s < LLAMA_MAX_SEQ; ++s) {
        ok = a.seq_pos_get(s) == b.seq_pos_get(s) && a.seq_pos_min(s) == b.seq_pos_min(s) && a.seq_pos_max(s) == b.seq_pos_max(s);
    }
    for (uint32_t n = 0; ok && n <= a.size(); n += 7) {
        ok = a.is_prefix_pos_ordered(n) == b.is_prefix_pos_ordered(n);
    }
    if (!ok) {
        fprintf(stderr, "kv-cells seq_rm: bookkeeping differs from the scan at iteration %d\n", it);
    }
    GGML_ASSERT(ok);
}

static void test_kv_cells_seq_rm_matches_scan() {
    std::mt19937 rng(32380);
    const uint32_t n_cells = 96;
    const int      n_seq   = 4;
    int n_freed_total = 0;
    for (int it = 0; it < 4000; ++it) {
        llama_kv_cells a;
        a.resize(n_cells);
        // random cells: shared prefixes (several seqs per cell), repeated positions, holes, shifted cells
        const int mode = it % 4;
        for (uint32_t i = 0; i < n_cells; ++i) {
            if (rng() % 5 == 0) {
                continue; // hole
            }
            llama_pos p = mode == 0 ? (llama_pos) i : mode == 1 ? (llama_pos) (rng() % 40) : (llama_pos) (i/2);
            a.pos_set(i, p);
            const uint32_t mask = 1 + rng() % ((1u << n_seq) - 1);
            for (int s = 0; s < n_seq; ++s) {
                if (mask & (1u << s)) {
                    a.seq_add(i, s);
                }
            }
            if (mode == 3 && rng() % 4 == 0) {
                a.pos_add(i, (llama_pos) (rng() % 7) - 3); // K-shift style move (may empty the cell)
            }
        }
        llama_kv_cells b = a;
        kv_cells_expect_same(a, b, it);
        // a few removals in a row on the same cells, like a server trimming drafts and purging SWA windows
        for (int k = 0; k < 3; ++k) {
            const llama_seq_id seq_id = rng() % n_seq;
            llama_pos p0 = (llama_pos) (rng() % 50) - 5;
            llama_pos p1 = rng() % 6 == 0 ? std::numeric_limits<llama_pos>::max() : p0 + (llama_pos) (rng() % 30);
            p0 = std::max<llama_pos>(p0, 0); // the kv-cache clamps p0 < 0 to 0 before calling either path
            std::vector<uint32_t> fa, fb;
            const uint32_t ra = a.seq_rm(seq_id, p0, p1, [&](uint32_t i) { fa.push_back(i); });
            const uint32_t rb = b.seq_rm_scan(seq_id, p0, p1, 0, b.size(), [&](uint32_t i) { fb.push_back(i); });
            std::sort(fa.begin(), fa.end());
            GGML_ASSERT(ra == rb);
            GGML_ASSERT(fa == fb);
            n_freed_total += (int) fa.size();
            kv_cells_expect_same(a, b, it);
        }
    }
    GGML_ASSERT(n_freed_total > 1000); // the cases really free cells
    printf("kv-cells seq_rm == scan: 4000 cases x 3 removals, %d cells freed, identical bookkeeping\n", n_freed_total);
}

// [UPSYNC-P2e] upstream #32309 (ref: https://github.com/ggml-org/llama.cpp/issues/32258): SWA cells shared by several sequences
// (e.g. after seq_cp in a unified cache) must be reused once they are masked for all of their sequences, otherwise they
// stay occupied forever. Runs on the default (LLAMA_KV_SWA_SHARED_REUSE unset = on).
static bool kv_add_one(llama_kv_cache & kv, llama_seq_id seq_id, llama_pos pos) {
    llama_token  token      = 0;
    int32_t      n_seq_id   = 1;
    llama_seq_id seq_ids[1] = { seq_id };
    llama_seq_id * seq_id_ptr = seq_ids;
    int32_t      seq_idx[LLAMA_MAX_SEQ];
    int8_t       output     = 1;
    std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
    seq_idx[seq_id] = 0;

    llama_ubatch ubatch = {};
    ubatch.b_equal_seqs = 1;
    ubatch.n_tokens     = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;
    ubatch.n_pos        = 1;
    ubatch.token        = &token;
    ubatch.pos          = &pos;
    ubatch.n_seq_id     = &n_seq_id;
    ubatch.seq_id       = &seq_id_ptr;
    ubatch.seq_id_unq   = seq_ids;
    ubatch.seq_idx      = seq_idx;
    ubatch.output       = &output;

    const auto sinfo = kv.find_slot(ubatch, false);
    if (sinfo.empty()) {
        return false;
    }
    kv.apply_ubatch(sinfo, ubatch);
    return true;
}

static void test_kv_swa_shared_prefix_reuse() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);

    const uint32_t kv_size = 8;
    const uint32_t n_swa   = 4;

    llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
    GGML_ASSERT(kv.get_size() == kv_size);

    // shared prefix [0, 1] of seq 0 and seq 1
    GGML_ASSERT(kv_add_one(kv, 0, 0));
    GGML_ASSERT(kv_add_one(kv, 0, 1));
    kv.seq_cp(0, 1, -1, -1);

    // fill the rest of the cache with tokens of each sequence that are still inside the window
    for (llama_pos pos = 2; pos < 5; ++pos) {
        GGML_ASSERT(kv_add_one(kv, 0, pos));
        GGML_ASSERT(kv_add_one(kv, 1, pos));
    }

    // the cache is full and only the shared cells are masked for both sequences (old code: no slot from here on)
    for (llama_pos pos = 5; pos < 16; ++pos) {
        GGML_ASSERT(kv_add_one(kv, 0, pos));
        GGML_ASSERT(kv_add_one(kv, 1, pos));
        GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
        GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
        GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
    }
    printf("kv-cache SWA shared-prefix cells reused: 22 tokens through an 8-cell unified cache\n");
}

// the prepare() dry run must list every cell apply_ubatch purges when a shared prefix cell is reused (Neon P0)
static void test_kv_purge_extra_shared_owner() {
    llama_kv_cells cells;
    cells.resize(8);
    for (uint32_t i = 0; i < 4; ++i) {           // cells 0..3: positions 0..3, shared by seq 0 and seq 1
        cells.pos_set(i, (llama_pos) i);
        cells.seq_add(i, 0);
        cells.seq_add(i, 1);
    }
    cells.pos_set(4, 4); cells.seq_add(4, 0);    // seq 0 went on alone
    std::vector<uint32_t> out;
    llama_kv_cells_purge_extra(cells, { 2 }, 0, out);  // the ubatch reuses shared cell 2 (pos 2)
    GGML_ASSERT((out == std::vector<uint32_t>{ 0, 1 }));
    llama_kv_cells_purge_extra(cells, { 2 }, 1, out);  // one sink: position 0 is never purged
    GGML_ASSERT((out == std::vector<uint32_t>{ 1 }));
    printf("kv-dryrun purge_extra lists the cells of every owner of a reused shared cell\n");
}

// [Q4RESTORE4U] A second cache that mirrors the first one's restored cells (the hybrid_idx indexer beside its attention
// cache) in a unified sliding-window cache: the first cache's find_slot() may reuse a window-masked cell that another
// sequence still occupies, so the mirror has to reuse it too (and purge it the same way) instead of refusing the restore.
struct kv_test_write : llama_io_write_i {
    std::vector<uint8_t> data;
    void write(const void * src, size_t size) override {
        const auto * p = static_cast<const uint8_t *>(src);
        data.insert(data.end(), p, p + size);
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        data.resize(data.size() + size);
        ggml_backend_tensor_get(tensor, data.data() + data.size() - size, offset, size);
    }
    size_t n_bytes() override { return data.size(); }
};

struct kv_test_read : llama_io_read_i {
    const std::vector<uint8_t> & data;
    size_t pos = 0;
    explicit kv_test_read(const std::vector<uint8_t> & data) : data(data) {}
    const uint8_t * take(size_t size) {
        GGML_ASSERT(pos + size <= data.size());
        pos += size;
        return data.data() + pos - size;
    }
    void read(void * dst, size_t size) override { memcpy(dst, take(size), size); }
    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        ggml_backend_tensor_set(tensor, take(size), offset, size);
    }
    size_t n_bytes() override { return pos; }
    size_t n_left() override { return data.size() - pos; }
};

// cells, positions and cell indices of one sequence
static std::vector<uint8_t> kv_test_save(llama_kv_cache & kv, llama_seq_id seq_id, llama_state_seq_flags flags) {
    kv_test_write io;
    kv.state_write(io, seq_id, flags);
    return io.data;
}

static void test_kv_swa_mirrored_restore() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);

    const uint32_t kv_size = 256; // the cache pads smaller sizes up
    const uint32_t n_swa   = 32;

    const auto make = [&]() {
        auto kv = std::make_unique<llama_kv_cache>(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 4, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv->get_size() == kv_size);
        kv->clear(true);
        return kv;
    };
    auto attn = make();
    auto idx  = make();

    const auto add = [&](llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
        for (llama_pos pos = p0; pos < p1; ++pos) {
            GGML_ASSERT(kv_add_one(*attn, seq_id, pos));
            GGML_ASSERT(kv_add_one(*idx,  seq_id, pos));
        }
    };

    // sequence 0: save it, then drop it (an idle slot going to the prompt cache)
    add(0, 0, 40);
    const auto saved_attn = kv_test_save(*attn, 0, 0);
    const auto saved_idx  = kv_test_save(*idx,  0, 0);
    attn->seq_rm(0, -1, -1);
    idx->seq_rm(0, -1, -1);

    // sequence 1 fills most of the ring and keeps its out-of-window cells
    add(1, 0, 240);

    const auto restore = [&](llama_kv_cache & a, llama_kv_cache & b) {
        llama_kv_cache::slot_info_vec_t sinfos;
        kv_test_read ra(saved_attn);
        a.state_read_sinfo(ra, 0, 0, &sinfos, nullptr);
        kv_test_read rb(saved_idx);
        b.state_read_sinfo(rb, 0, 0, nullptr, &sinfos);
    };
    restore(*attn, *idx);

    for (llama_seq_id s = 0; s < 2; ++s) {
        GGML_ASSERT(attn->seq_pos_min(s) == idx->seq_pos_min(s));
        GGML_ASSERT(attn->seq_pos_max(s) == idx->seq_pos_max(s));
        // same cells at the same indices
        GGML_ASSERT(kv_test_save(*attn, s, LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) ==
                    kv_test_save(*idx,  s, LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT));
    }
    GGML_ASSERT(attn->seq_pos_max(0) == 39 && attn->seq_pos_max(1) == 239);
    GGML_ASSERT(attn->seq_pos_max(0) - attn->seq_pos_min(0) + 1 >= (llama_pos) n_swa);
    GGML_ASSERT(attn->seq_pos_min(1) > 0); // the restore did take masked cells of sequence 1

    // a mirror that has really drifted (an in-window cell the first cache does not hold) is still refused
    auto attn2 = make();
    auto idx2  = make();
    for (llama_pos pos = 0; pos < 8; ++pos) {
        GGML_ASSERT(kv_add_one(*idx2, 1, pos));
    }
    bool threw = false;
    try {
        restore(*attn2, *idx2);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    GGML_ASSERT(threw);
    GGML_ASSERT(idx2->seq_pos_min(1) == 0 && idx2->seq_pos_max(1) == 7);
    printf("kv-cache mirrored SWA restore reuses masked cells and stays in step\n");
}

// [Q4RESTORE4U] A context checkpoint (PARTIAL_ONLY | KEEP_LAYOUT) restored after the prompt-cache restores, in a ring
// shared by four sequences: one sequence alone had filled the ring, so its checkpoint carries far more cells than the
// window. They no longer fit beside the other sequences, and both mirrored caches must leave out the same masked ones.
static void test_kv_swa_mirrored_checkpoint() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);

    const uint32_t kv_size = 256;
    const uint32_t n_swa   = 48;

    const auto make = [&]() {
        auto kv = std::make_unique<llama_kv_cache>(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 4, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        kv->clear(true);
        return kv;
    };
    auto attn = make();
    auto idx  = make();

    const auto add = [&](llama_seq_id seq_id, llama_pos n) {
        for (llama_pos pos = 0; pos < n; ++pos) {
            GGML_ASSERT(kv_add_one(*attn, seq_id, pos));
            GGML_ASSERT(kv_add_one(*idx,  seq_id, pos));
        }
    };
    const auto restore = [&](const std::vector<uint8_t> & data_attn, const std::vector<uint8_t> & data_idx,
            llama_seq_id seq_id, llama_state_seq_flags flags) {
        llama_kv_cache::slot_info_vec_t sinfos;
        kv_test_read ra(data_attn);
        attn->state_read_sinfo(ra, seq_id, flags, &sinfos, nullptr);
        kv_test_read rb(data_idx);
        idx->state_read_sinfo(rb, seq_id, flags, nullptr, &sinfos);
        GGML_ASSERT(ra.n_left() == 0 && rb.n_left() == 0);
    };

    const llama_state_seq_flags ckpt_flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT;

    std::vector<std::vector<uint8_t>> plain_attn, plain_idx;
    std::vector<uint8_t> ckpt_attn, ckpt_idx;
    for (llama_seq_id s = 0; s < 4; ++s) {
        add(s, 200);
        if (s == 0) {
            ckpt_attn = kv_test_save(*attn, s, ckpt_flags);
            ckpt_idx  = kv_test_save(*idx,  s, ckpt_flags);
        }
        plain_attn.push_back(kv_test_save(*attn, s, 0));
        plain_idx.push_back (kv_test_save(*idx,  s, 0));
        attn->seq_rm(s, -1, -1);
        idx->seq_rm(s, -1, -1);
    }

    // the prompt-cache restores (the window of every sequence), then the checkpoint restore of sequence 0
    for (llama_seq_id s = 0; s < 4; ++s) {
        restore(plain_attn[s], plain_idx[s], s, 0);
    }
    restore(ckpt_attn, ckpt_idx, 0, ckpt_flags);

    for (llama_seq_id s = 0; s < 4; ++s) {
        GGML_ASSERT(attn->seq_pos_max(s) == 199 && idx->seq_pos_max(s) == 199);
        GGML_ASSERT(attn->seq_pos_min(s) == idx->seq_pos_min(s));
        // the whole window is there, and both caches hold the same cells at the same indices
        GGML_ASSERT(attn->seq_pos_max(s) - attn->seq_pos_min(s) + 1 >= (llama_pos) n_swa);
        GGML_ASSERT(kv_test_save(*attn, s, LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) ==
                    kv_test_save(*idx,  s, LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT));
        GGML_ASSERT(kv_test_save(*attn, s, 0) == plain_attn[s]);
    }
    printf("kv-cache mirrored SWA checkpoint restore drops the same masked cells in both caches\n");
}

int main() {
    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    test_kv_cells_seq_rm_matches_scan();
    test_kv_swa_shared_prefix_reuse();
    test_kv_swa_mirrored_restore();
    test_kv_swa_mirrored_checkpoint();
    test_kv_purge_extra_shared_owner();

    llama_backend_free();
    return 0;
}
