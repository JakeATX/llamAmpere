// Checkpoints of a sliding-window cache that a helper thread fills (LLAMA_CKPT_LAND=1) against copies made at once: the same bytes, also after more tokens have gone
// over the cells, with two of them on their way, with a shared one, in a buffer used before, and after the context is gone. Without a card every copy is made at once.
// usage: test-ckpt-land -m <gemma4-dense.gguf> [common args]
#include "arg.h"
#include "common.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <vector>

int main(int argc, char ** argv) {
#ifdef _WIN32
    _putenv_s("LLAMA_CKPT_LAND", "3");
#else
    setenv("LLAMA_CKPT_LAND", "3", 1);
#endif
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    llama_model_ptr model(llama_model_load_from_file(params.model.path.c_str(), common_model_params_to_llama(params)));
    if (!model || llama_model_n_swa(model.get()) <= 0) {
        fprintf(stderr, "no model with a sliding window\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    uint32_t rng = 5;
    const auto next = [&](const uint32_t n) { rng = rng*1664525u + 1013904223u; return (rng >> 8) % n; };

    constexpr int n_seq = 2;
    auto cp = common_context_params_to_llama(params);
    cp.n_seq_max = n_seq;
    cp.n_ctx     = 16384*n_seq;
    cp.n_batch   = 1024;
    cp.n_ubatch  = 512;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx) {
        return 1;
    }

    struct pair {
        common_prompt_checkpoint shared, at_once;
    };
    std::list<pair> list;
    std::vector<uint8_t> spare;
    llama_pos pos[n_seq] = {};
    int n_wrong = 0, n_checked = 0, n_helper = 0;
    size_t largest = 0;
    const auto check = [&](const pair & p) {
        ++n_checked;
        if (p.shared.data_tgt.empty() || p.shared.data_tgt.size() != p.at_once.data_tgt.size() || p.shared.data_tgt != p.at_once.data_tgt) {
            ++n_wrong;
        }
    };
    const auto read = [&](const int s, const int n) {
        llama_batch batch = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            common_batch_add(batch, next(n_vocab), pos[s]++, { (llama_seq_id) s }, i + 1 == n);
        }
        const bool ok = llama_decode(ctx.get(), batch) == 0;
        llama_batch_free(batch);
        return ok;
    };
    const auto save = [&](const int s) {
        common_prompt_checkpoint c;
        c.update_tgt(ctx.get(), s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ASYNC, &spare);
        n_helper += llama_state_seq_landing(ctx.get()) != 0;
        largest = std::max(largest, c.data_tgt.size());
        list.emplace_back();
        list.back().shared = c; // two owners of the same bytes until c goes
    };
    for (int round = 0; round < 40; ++round) {
        const int s = round % n_seq;
        if (!read(s, 40 + next(700))) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        const size_t before = list.size();
        save(s);
        if (round % 3 == 0 && pos[1 - s] > 0) {
            save(1 - s); // both staging buffers in use
        }
        size_t i = 0;
        for (auto & p : list) {
            if (i++ >= before) {
                p.at_once.update_tgt(ctx.get(), i == before + 1 ? s : 1 - s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }
        }
        if (round % 4 == 1) {
            check(list.back()); // most likely still on its way
        }
        while (list.size() > 5) {
            check(list.front());
            auto used = list.front().shared.data_tgt.take_unique();
            if (used.empty()) {
                ++n_wrong; // nobody else holds it
            }
            if (used.capacity() > spare.capacity()) {
                spare.swap(used);
            }
            common_buf_free(std::move(used));
            list.pop_front();
        }
    }
    if (!read(0, 300)) {
        return 1;
    }
    save(0);
    list.back().at_once.update_tgt(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    save(1);
    list.back().at_once.update_tgt(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    ctx.reset();
    for (const auto & p : list) {
        check(p);
    }
    printf("%s: %d of %d checkpoints differ from the copy made at once, %d filled by a helper thread, largest %.2f MiB\n", n_wrong ? "FAIL" : "ok", n_wrong, n_checked,
            n_helper, largest/1048576.0);
    const bool on_card = params.n_gpu_layers != 0 && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
    if (on_card && n_helper == 0) {
        printf("FAIL: a card, but no helper thread\n");
        return 1;
    }
    return n_wrong ? 1 : 0;
}
