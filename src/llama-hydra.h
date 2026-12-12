#pragma once

// HYDRA (-sm tensor, 2 cards): some layers run data-parallel (a "DP block": each card runs whole layers on the rows of
// its own users, no synchronization inside the block), the rest stay tensor-split. Off unless LLAMA_TSPLIT_HYDRA is set.
//
//   LLAMA_TSPLIT_HYDRA=<spec>   spec = comma list of  a-b (layers [a,b))  |  first:K  |  last:K  |  all (every layer but the last)  |  recr[:K] (the first K recurrent layers),  or  auto[!][:<reserve MiB>]
//   (automatic block [0,K) from the free memory and the measured per-layer penalty, see llama_model_base::hydra_pick_auto)
//
// A user (sequence) lives on card (seq_id & 1) for its whole life: the layers of a DP block keep its KV rows on that card
// only, and the ubatch rows are grouped so that the card-0 rows come first (llama_batch_allocr::split_simple).

#include "llama.h"
#include "llama-arch.h"
#include "ggml-backend.h"

struct llama_model;
struct llama_ubatch;

// the LLAMA_TSPLIT_HYDRA string, or nullptr when unset / "0" / "off"
const char * llama_hydra_env();

// card of a sequence
static inline int llama_hydra_seq_dev(llama_seq_id s) { return (int) (s & 1); }

// ubatch rows owned by card 0 when the rows are grouped (card 0 first); -1 when they are not grouped or a row has several
// sequence ids; n_tokens when the ubatch carries no sequence ids (graph reserve)
int32_t llama_hydra_dev0_rows(const llama_ubatch & ub);

// arches whose graph builder carries the DP block hook, and the measured per-layer split penalty used by the auto picker
bool  llama_hydra_arch_supported(llm_arch arch);
float llama_hydra_split_penalty_ms(llm_arch arch);

// true when this model runs with a hydra policy (at least one DP layer)
bool llama_hydra_active(const llama_model & model);
bool llama_hydra_dp_layer(const llama_model & model, int il);

// set when a model of this process runs with the policy (the cache refusals key on this, not on the env variable)
void llama_hydra_set_active();
bool llama_hydra_process_active();

// RAII guard: directs MIRRORED meta-tensor reads to seq_id's owning card (seq_id & 1) during state_write
struct llama_hydra_read_dev_guard {
    int  prev   = 0;
    bool active = false;
    explicit llama_hydra_read_dev_guard(llama_seq_id seq_id) {
        if (llama_hydra_process_active() && seq_id >= 0) {
            prev = ggml_backend_meta_set_mirrored_read_dev(llama_hydra_seq_dev(seq_id));
            active = true;
        }
    }
    ~llama_hydra_read_dev_guard() {
        if (active) {
            ggml_backend_meta_set_mirrored_read_dev(prev);
        }
    }
    llama_hydra_read_dev_guard(const llama_hydra_read_dev_guard &) = delete;
    llama_hydra_read_dev_guard & operator=(const llama_hydra_read_dev_guard &) = delete;
};
