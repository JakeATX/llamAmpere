#pragma once

// [S2-BORROW] prefix borrow between live slots (agent cache).
//
// LLAMA_CACHE_BORROW=1 (default off; unset/0 = off): a request that lands on a slot which holds less of its prompt
// than another live slot does (sub-agent prompts that share the parent's prefix) copies that slot's KV streams and
// one of its prompt checkpoints, and resumes at the checkpoint instead of reading the shared prefix again.
// The donor slot, its tokens and its checkpoints are not changed. Models whose memory cannot be cut at any position
// (recurrent / hybrid) only; see server_context::borrow_prompt_prefix for the full list of cases left alone.
//
// LLAMA_CACHE_BORROW_MIN=N   (default 256): smallest gain in tokens over what the slot already holds.
// LLAMA_CACHE_BORROW_BUSY=0  : only idle slots donate (default: slots that are reading a prompt or generating too).
// LLAMA_CACHE_BORROW_STARTED=1 (default off, needs LLAMA_CACHE_BORROW=1): a slot that was handed a task in the same
//   queue pass and has not started it yet may donate too. Sub-agent requests that arrive together all land in that
//   pass: the first takes the parent's slot, and without this the others see it as "started" and read the prompt.

#include <cstddef>
#include <cstdint>
#include <vector>

// W-REC-2b sub-flags (each default off, each needs LLAMA_CACHE_BORROW=1):
// LLAMA_CACHE_BORROW_SWA=1   sliding-window models (Inkling) may borrow too: the borrowed checkpoint carries the window
//   rows and the recurrent state (partial state), so STARTED restores it over the copied streams as on the slot's own prompt.
// LLAMA_CACHE_BORROW_PART=1  models whose memory can be cut anywhere (plain attention, no checkpoints): copy the donor's
//   streams and cut them at the common prefix (one prompt token left to read). Not with a drafter that keeps per-sequence
//   state (no checkpoint holds it).
// LLAMA_CACHE_BORROW_ROUTE=1 routing: a request whose LCP pick is a slot it would cut by >= the min gain goes to an EMPTY
//   idle slot instead and borrows from that slot, so the parent's content stays. No empty slot = the old pick.
bool   server_prefix_borrow_enabled();
bool   server_prefix_borrow_swa();
bool   server_prefix_borrow_part();
bool   server_prefix_borrow_route();
bool   server_prefix_borrow_busy_donor();
bool   server_prefix_borrow_started_donor();
size_t server_prefix_borrow_min_gain();

// [PFX-FORK] LLAMA_CACHE_BORROW_FORK=N (default 0 = off, needs LLAMA_CACHE_BORROW=1): keep the live slot whole. A request
// that the server would hand to an idle slot by prompt similarity, and that would cut at least N tokens off that
// slot's content (a sub-agent forking from its parent, a second chat with the same start), goes to an EMPTY idle slot
// instead and borrows the shared prefix there; the slot it forked from keeps its whole conversation. When no empty
// slot is free or nothing can be borrowed, the request takes the similar slot as without the flag.
size_t server_prefix_borrow_fork_tail();

// what the pick needs to know about one prompt checkpoint of a donor slot
struct server_prefix_borrow_ckpt {
    int64_t n_tokens   = 0;    // prompt tokens the checkpoint covers
    int64_t pos_min    = 0;
    int64_t pos_max    = 0;
    bool    restorable = true; // caller's checks: target bytes present, drafter part present when needed, a plain
                               // (not sealed-exact) checkpoint, reachable by seq_rm
};

// Index of the checkpoint to borrow, or -1.
//   donor_tokens  tokens the donor slot holds
//   lcp           common prefix of the donor's tokens and the new prompt
//   have          tokens the receiving slot can already reuse for the new prompt
//   min_gain      smallest accepted n_tokens - have
// The pick is the checkpoint with the most tokens that lies fully inside the common prefix and leaves at least one
// prompt token to evaluate (pos_max < lcp, n_tokens <= lcp), covers more than one token, and beats `have` by min_gain.
int server_prefix_borrow_pick(const std::vector<server_prefix_borrow_ckpt> & ckpts,
        size_t donor_tokens, size_t lcp, size_t have, size_t min_gain);

// LLAMA_CACHE_BORROW_PART: tokens to take from a donor that holds donor_tokens and shares lcp with a prompt of
// prompt_len tokens (one prompt token is always left to read), or 0 when that does not beat `have` by min_gain
size_t server_prefix_borrow_part_len(size_t donor_tokens, size_t lcp, size_t prompt_len, size_t have, size_t min_gain);

// Sliding-window attention drops older cells as a slot advances: true when a slot holding [pos_min, pos_next - 1]
// still retains every cell required to evaluate the next token at position pos_next.
bool server_prefix_borrow_has_swa_cells(int32_t pos_min, int32_t pos_next, int32_t n_swa);

// LLAMA_CACHE_BORROW_ROUTE: route a request away from the slot its LCP pick chose (slot_tokens held, lcp shared) when
// using that slot would cut at least min_gain of its tokens
bool server_prefix_borrow_route_away(size_t slot_tokens, size_t lcp, size_t min_gain);

// [XFER] LLAMA_CACHE_XFER_CKPTS=N (default 0 = off): checkpoint transfer. A prefix that moves to another slot (the borrow
// between live slots, LLAMA_CACHE_BORROW=1, or the share from a RAM cache entry, LLAMA_CACHE_RADIX_SHARE=1) takes up to N
// further prompt checkpoints of its conversation along, the newest ones below the one it resumes at. Without them the
// receiving slot can only roll back to that one checkpoint; an earlier fork or edit reads the prompt from the start.
// Each transferred checkpoint is a host copy (the source keeps its own).
size_t server_prefix_xfer_ckpts();

// Indexes (ascending) of the checkpoints to transfer with the one at `picked`: up to n_max restorable checkpoints that
// cover fewer tokens than it and end at or before it, largest first. picked < 0 or n_max == 0: none.
std::vector<int> server_prefix_xfer_pick(const std::vector<server_prefix_borrow_ckpt> & ckpts, int picked, size_t n_max);

// host bytes a borrow adds to the receiving slot (checkpoint copy + token list); false on overflow
bool server_prefix_borrow_bytes(size_t ckpt_bytes, size_t ckpt_struct_bytes, size_t n_tokens, size_t token_bytes, size_t & need);

// running counts for the ENGAGED log line (server thread only)
struct server_prefix_borrow_counts {
    uint64_t engaged = 0; // borrows done
    uint64_t tokens  = 0; // prompt tokens taken from donors
    uint64_t failed  = 0; // borrows given up after a donor was picked (the slot then reads the full prompt)
};
server_prefix_borrow_counts & server_prefix_borrow_stats();
