// LLAMA_VERIFY_RAGGED: the KV cache side of a ragged verify ubatch (several streams, a different row count each).
// A generated 2-layer llama (CPU only, no model file), a per-stream F16 cache of 4 sequences. For a ragged ubatch
// {3, 5, 1, 8} it checks, per stream, against the same rows sent as a one-sequence ubatch:
//   find_slot cells, apply_ubatch positions, k/v idxs (stream-major rows), and the one-plane KQ mask rows.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "llama-cpp.h"
#include "gguf.h"

#include "../src/llama-kv-cache.h"
#include "../src/llama-model.h"
#include "../src/llama-arch.h"
#include "test-kv-writer.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static const uint32_t n_vocab = 64, head_dim = 64, n_layer = 2, kv_size = 64, n_seq = 4;

static void require(bool ok, const std::string & what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

static void tensor_data(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 gen(std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.1f);
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    std::vector<float> tmp(ggml_nelements(tensor));
    for (auto & v : tmp) v = dis(gen);
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static llama_model * make_model() {
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer ms(LLM_ARCH_LLAMA, meta);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(4096));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             2*head_dim);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
        std::vector<std::string> tokens(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) tokens[i] = "tok_" + std::to_string(i);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(n_vocab, 0.0f));
    }
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices; // CPU only, also in a CUDA build
    llama_model * model = llama_model_init_from_user(meta, tensor_data, nullptr, mp);
    gguf_free(meta);
    return model;
}

// a ubatch of whole sequences, stream-major: seqs[s] = (seq id, positions); ragged = per-sequence row counts
static llama_ubatch make_ubatch(const std::vector<std::pair<llama_seq_id, std::vector<llama_pos>>> & seqs, bool ragged) {
    auto d = std::make_shared<llama_ubatch::data_t>();
    uint32_t n = 0, n_max = 0;
    for (const auto & sq : seqs) {
        n += sq.second.size();
        n_max = std::max<uint32_t>(n_max, sq.second.size());
    }
    d->seq_id_data.reserve(n);
    d->seq_idx.assign(LLAMA_MAX_SEQ, -1);
    for (const auto & sq : seqs) {
        d->seq_idx[sq.first] = d->seq_id_unq.size();
        d->seq_id_unq.push_back(sq.first);
        if (ragged) {
            d->seq_rows.push_back(sq.second.size());
        }
        for (const llama_pos p : sq.second) {
            d->token.push_back(1);
            d->pos.push_back(p);
            d->n_seq_id.push_back(1);
            d->seq_id_data.push_back(sq.first);
            d->output.push_back(1);
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        d->seq_id.push_back(&d->seq_id_data[i]);
    }
    llama_ubatch ub = {};
    ub.b_equal_seqs = 1;
    ub.n_tokens     = n;
    ub.n_seq_tokens = n_max;
    ub.n_seqs       = ub.n_seqs_unq = seqs.size();
    ub.n_pos        = 1;
    ub.token        = d->token.data();
    ub.pos          = d->pos.data();
    ub.n_seq_id     = d->n_seq_id.data();
    ub.seq_id       = d->seq_id.data();
    ub.seq_id_unq   = d->seq_id_unq.data();
    ub.seq_idx      = d->seq_idx.data();
    ub.output       = d->output.data();
    ub.data         = d;
    return ub;
}

static std::vector<llama_pos> range(llama_pos p0, uint32_t n) {
    std::vector<llama_pos> r(n);
    for (uint32_t i = 0; i < n; ++i) r[i] = p0 + (llama_pos) i;
    return r;
}

int main() {
    ggml_backend_load_all();
    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    try {
        llama_model_ptr model(make_model());
        require(model != nullptr, "generated model");
        llama_kv_cache cache(*model, /*no_alloc*/ false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false,
                /*offload*/ false, /*unified*/ false, kv_size, n_seq, 0, LLAMA_SWA_TYPE_NONE, nullptr, {}, {}, {});
        require(cache.get_n_stream() == n_seq, "one stream per sequence");

        // prompts of unequal length per stream
        const uint32_t prompt[n_seq] = {10, 20, 7, 30};
        for (uint32_t s = 0; s < n_seq; ++s) {
            const llama_ubatch ub = make_ubatch({{(llama_seq_id) s, range(0, prompt[s])}}, false);
            const auto si = cache.find_slot(ub, true);
            require(!si.empty() && !si.ragged && si.size() == prompt[s], "prompt slot");
            cache.apply_ubatch(si, ub);
        }

        // the verify round: draft widths 2, 4, 0, 7 -> rows 3, 5, 1, 8
        const uint32_t rows[n_seq] = {3, 5, 1, 8};
        std::vector<std::pair<llama_seq_id, std::vector<llama_pos>>> seqs;
        for (uint32_t s = 0; s < n_seq; ++s) {
            seqs.push_back({(llama_seq_id) s, range(prompt[s], rows[s])});
        }
        const llama_ubatch rag = make_ubatch(seqs, true);
        require(rag.is_ragged() && rag.n_tokens == 17, "ragged ubatch");

        const auto si = cache.find_slot(rag, false);
        require(!si.empty() && si.ragged && si.n_stream() == n_seq && si.n_tokens() == 17 && si.size_max() == 8, "ragged slot");
        uint32_t off = 0;
        for (uint32_t s = 0; s < n_seq; ++s) {
            require(si.size_s(s) == rows[s] && si.off_s(s) == off, "per-stream rows and offsets");
            const auto ref = cache.find_slot(make_ubatch({seqs[s]}, false), false);
            require(ref.idxs[0] == si.idxs[s] && ref.strm[0] == si.strm[s], "stream " + std::to_string(s) + ": same cells as a one-sequence ubatch");
            off += rows[s];
        }
        cache.apply_ubatch(si, rag);
        for (uint32_t s = 0; s < n_seq; ++s) {
            require(cache.seq_pos_max(s) == (llama_pos) (prompt[s] + rows[s] - 1), "positions applied per stream");
        }

        ggml_init_params ip = { 16*ggml_tensor_overhead(), nullptr, /*no_alloc*/ true };
        ggml_context * ctx = ggml_init(ip);
        const int64_t n_kv = cache.get_n_kv(si);
        ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, rag.n_tokens);
        ggml_tensor * v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, rag.n_tokens);
        ggml_tensor * mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, rag.n_tokens, 1, 1);
        std::vector<ggml_tensor *> refs;
        for (uint32_t s = 0; s < n_seq; ++s) {
            refs.push_back(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, rows[s], 1, 1));
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        require(buf != nullptr, "host buffer");

        cache.set_input_k_idxs(k_idxs, &rag, si);
        cache.set_input_v_idxs(v_idxs, &rag, si);
        const int64_t * kd = (const int64_t *) k_idxs->data;
        const int64_t * vd = (const int64_t *) v_idxs->data;
        for (uint32_t s = 0; s < n_seq; ++s) {
            for (uint32_t i = 0; i < rows[s]; ++i) {
                const int64_t want = (int64_t) si.strm[s]*cache.get_size() + si.idxs[s][i];
                require(kd[si.off_s(s) + i] == want && vd[si.off_s(s) + i] == want, "k/v idxs stream-major");
            }
        }

        cache.set_input_kq_mask(mask, &rag, true);
        const ggml_fp16_t * md = (const ggml_fp16_t *) mask->data;
        for (uint32_t s = 0; s < n_seq; ++s) {
            const llama_ubatch one = make_ubatch({seqs[s]}, false);
            cache.set_input_kq_mask(refs[s], &one, true);
            const ggml_fp16_t * rd = (const ggml_fp16_t *) refs[s]->data;
            require(memcmp(md + si.off_s(s)*n_kv, rd, rows[s]*n_kv*sizeof(ggml_fp16_t)) == 0,
                    "stream " + std::to_string(s) + ": mask rows equal the one-sequence mask");
            for (uint32_t i = 0; i < rows[s]; ++i) {
                uint32_t keep = 0;
                for (int64_t j = 0; j < n_kv; ++j) {
                    keep += std::isfinite(ggml_fp16_to_fp32(md[(si.off_s(s) + i)*n_kv + j])) ? 1 : 0;
                }
                require(keep == prompt[s] + i + 1, "causal row sees its own stream's cells only");
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    } catch (const std::exception & e) {
        fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    llama_backend_free();
    printf("test-verify-ragged: OK\n");
    return 0;
}
