#pragma once

// [KEEPTHINK] LLAMA_SERVER_KEEP_THINKING=1 (default off): when a chat request sends back an earlier assistant reply
// without its reasoning, and a slot's cache still holds the reasoning the server generated for exactly that reply,
// put the reasoning back into the message before the template renders it. The prompt is then the same text a client
// that sends reasoning_content back would produce, it matches the slot cache, and only the new tail is prefilled.
//
// Rules:
//  - an explicit client choice wins: chat_template_kwargs preserve_thinking=false / clear_thinking=true or the request
//    field keep_thinking=false turn it off for that request;
//  - a reply is matched by its exact content + tool calls (id, name, canonical arguments); a key that maps to two
//    different reasonings, or two replies that map to one generation, are skipped;
//  - the re-rendered prompt must hold the generation's first tokens at the same position after the same token prefix
//    as when it was generated (edited history, a different system prompt or a re-tokenized boundary fail this);
//  - re-insertion never pushes the prompt over the slot's n_ctx minus a reply reserve: the oldest re-inserted
//    reasoning is dropped first (logged).

#include "chat.h"
#include "llama.h"

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

bool server_keepthink_enabled(); // LLAMA_SERVER_KEEP_THINKING=1, read once

// first generated tokens kept per entry to recognise the reply in a slot cache / a rendered prompt
constexpr size_t KEEPTHINK_HEAD = 16;

// FNV-1a over token ids; pass the previous value to continue
uint64_t keepthink_hash(const llama_token * toks, size_t n, uint64_t h = 1469598103934665603ULL);

// "" when the message cannot be matched (not assistant, media parts, nothing to match on)
std::string keepthink_msg_key(const common_chat_msg & msg);

struct keepthink_match {
    size_t       msg_idx   = 0;
    uint64_t     seq       = 0;
    int          id_slot   = -1;
    int          n_ctx     = 0;
    int64_t      gen_start = 0;
    uint64_t     prefix_hash = 0;
    llama_tokens head;
    std::string  reasoning;
};

struct keepthink_stats {
    int n_candidates   = 0; // assistant replies without reasoning that have a key
    int n_found        = 0; // matched an entry
    int n_missing      = 0; // no live entry (no cache, different text)
    int n_ambiguous    = 0; // one key -> two reasonings, or one entry -> two replies
    int n_other_slot   = 0; // entry on another slot than the newest match
    int n_order        = 0; // entry positions not increasing with message order
    int n_prefix       = 0; // rendered prompt does not reproduce the generation's prefix + first tokens
    int n_dropped_ctx  = 0; // dropped (oldest first) so the prompt fits n_ctx
    int n_tokens_dropped_ctx = 0;
};

class keepthink_store {
  public:
    explicit keepthink_store(size_t cap = 4096) : cap(cap) {}

    // main thread, at a final response: the slot cache holds the generation at [gen_start, gen_start + head) after a
    // prefix with hash prefix_hash
    void record(int id_slot, int id_task, int n_ctx, int64_t gen_start, uint64_t prefix_hash, llama_tokens head);

    // HTTP thread, when the final message is parsed: attach what the client received. Empty reasoning drops the entry.
    bool attach(int id_slot, int id_task, const common_chat_msg & msg);

    // main thread, after a slot's tokens may have changed: keep only the entries of id_slot the cache still holds
    // (tok(i) returns the cache token at index i, n = cache size). Returns the number dropped.
    size_t revalidate(int id_slot, size_t n, const std::function<llama_token(size_t)> & tok);

    std::vector<keepthink_match> lookup(const std::vector<common_chat_msg> & msgs, keepthink_stats & st) const;

    size_t size() const;
    void   clear();

  private:
    struct entry {
        uint64_t     seq       = 0;
        int          id_slot   = -1;
        int          id_task   = -1;
        int          n_ctx     = 0;
        int64_t      gen_start = 0;
        uint64_t     prefix_hash = 0;
        llama_tokens head;
        bool         attached = false;
        std::string  key;
        std::string  reasoning;
    };

    void trim_locked();

    mutable std::mutex mtx;
    std::vector<entry> entries; // oldest first
    uint64_t           next_seq = 1;
    size_t             cap;
};

keepthink_store & server_keepthink_store();

// a request opted out: chat_template_kwargs (values are JSON text) preserve_thinking=false or clear_thinking=true,
// or keep_thinking=false in the request body
bool keepthink_client_opted_out(const std::map<std::string, std::string> & kwargs, bool body_keep_thinking_false);

using keepthink_render_fn =
    std::function<std::string(const std::vector<common_chat_msg> &, const std::map<std::string, std::string> &)>;
using keepthink_tokenize_fn = std::function<llama_tokens(const std::string &)>;

struct keepthink_result {
    bool            engaged = false;
    std::string     why;                // why it did not engage (or "" when it did)
    keepthink_stats st;
    int             n_reinserted     = 0;
    int             id_slot          = -1;
    int             n_ctx            = 0;
    int             n_tokens_with    = 0; // prompt tokens with the reasoning put back
    int             n_tokens_without = 0; // prompt tokens as the client sent it
    int             n_diverge        = 0; // common prefix of the two prompts: where the stripped prompt leaves the cache
    bool            forced_preserve  = false;
    std::vector<size_t> msg_idx;          // messages that got reasoning back
};

// Plan and apply. On success msgs/kwargs are modified in place (reasoning_content set, preserve_thinking=true when the
// template has that switch and the client did not set it). n_predict <= 0: reserve min(4096, n_ctx / 8) for the reply.
keepthink_result keepthink_apply(std::vector<common_chat_msg> &         msgs,
                                 std::map<std::string, std::string> &   kwargs,
                                 const std::string &                    tmpl_src,
                                 int                                    n_predict,
                                 const keepthink_store &                store,
                                 const keepthink_render_fn &            render,
                                 const keepthink_tokenize_fn &          tokenize);
