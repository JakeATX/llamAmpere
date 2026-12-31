// VERIFY-PRESTAGE (opt-in: LLAMA_SPEC_VERIFY_PRESTAGE=1, set by the caller that arms the hook).
//
// A speculative round runs: draft (drafter graph on the GPU, host waits for the ids) -> verify (target decode: host
// prepares the batch, the memory slots and the graph inputs while the GPU is idle, then submits the graph).
// With the hook armed the drafter's caller returns placeholder draft tokens right after it launched the draft graph;
// the target then prepares the verify ubatch as usual, and just before the graph is submitted the hook waits for the
// drafter, hands back the real ids and the context uploads them. The target's host preparation so runs while the GPU
// is busy with the draft. Positions, masks, memory slots and the graph do not depend on the ids, so the computed
// batch is the one the caller would have decoded with the real ids from the start.
//
// Only the token id input is rewritten, so the hook is limited to the Inkling 2 target graphs, whose single use of
// the ids is the embedding lookup of llm_graph_input_embd.

#include "llama-context.h"
#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-model.h"

#include <cstring>

bool llama_context::set_verify_prestage(llama_verify_prestage_cb cb, void * user) {
    if (cb == nullptr) {
        verify_prestage_cb      = nullptr;
        verify_prestage_cb_user = nullptr;
        return true;
    }
    if (model.graph_family() != LLM_ARCH_INKLING2 && model.graph_family() != LLM_ARCH_INKLING2_LOOP) {
        return false;
    }
    verify_prestage_cb      = cb;
    verify_prestage_cb_user = user;
    return true;
}

void llama_context::verify_prestage_run(llm_graph_result * res, const llama_ubatch & ubatch) {
    // a verify ubatch: token rows of one sequence, every row an output, at most 16 rows (the caller checks the rest)
    if (res == nullptr || ubatch.token == nullptr || ubatch.embd != nullptr || ubatch.embd_row != nullptr ||
            ubatch.embd_state != nullptr || ubatch.is_mixed() || ubatch.n_seqs_unq != 1 || ubatch.n_tokens < 2 ||
            ubatch.n_tokens > 16 || (int64_t) n_outputs != (int64_t) ubatch.n_tokens || b1_cur.active) {
        return;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != ubatch.seq_id[0][0] || !ubatch.output[i]) {
            return;
        }
    }
    // the one id input of the graph; anything else and the hook stays armed for its owner to drop
    ggml_tensor * tokens = nullptr;
    for (auto & input : res->inputs) {
        if (auto * e = dynamic_cast<llm_graph_input_embd *>(input.get())) {
            if (tokens != nullptr || e->tokens == nullptr || e->mixed_tokens != nullptr) {
                return;
            }
            tokens = e->tokens;
        }
    }
    if (tokens == nullptr || tokens->type != GGML_TYPE_I32 || tokens->ne[0] != (int64_t) ubatch.n_tokens) {
        return;
    }

    // one-shot: cleared before the call, so the callback may arm a new one
    const llama_verify_prestage_cb cb = verify_prestage_cb;
    void * const user                 = verify_prestage_cb_user;
    verify_prestage_cb      = nullptr;
    verify_prestage_cb_user = nullptr;

    llama_token ids[16];
    std::memcpy(ids, ubatch.token, ubatch.n_tokens * sizeof(llama_token));
    if (!cb(user, ubatch.seq_id[0][0], ubatch.pos[0], (int32_t) ubatch.n_tokens, ids)) {
        return;
    }
    // row 0 is the committed token and never changes; a callback that returns an id outside the vocabulary is ignored
    const llama_token n_vocab = (llama_token) model.vocab.n_tokens();
    if (ids[0] != ubatch.token[0]) {
        return;
    }
    for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
        if (ids[i] < 0 || ids[i] >= n_vocab) {
            return;
        }
    }
    std::memcpy(ubatch.token, ids, ubatch.n_tokens * sizeof(llama_token));
    ggml_backend_tensor_set(tokens, ubatch.token, 0, ubatch.n_tokens * ggml_element_size(tokens));
    n_verify_prestage++;
}

bool llama_set_verify_prestage(llama_context * ctx, llama_verify_prestage_cb cb, void * user) {
    return ctx != nullptr && ctx->set_verify_prestage(cb, user);
}
