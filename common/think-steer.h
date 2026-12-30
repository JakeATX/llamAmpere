#pragma once

#include "llama.h"

#include <cstdint>
#include <utility>
#include <vector>

// When a control vector acts inside the thinking block only: whether a row is steered depends on the tokens up to and
// including it, on nothing else. A prompt that is read again, a cached one and a draft that is checked in one batch
// therefore all get the same answer.
//
// The first token behind a start tag is thinking token 1. Rows of thinking tokens n_start + 1 .. n_deadline are steered
// (n_deadline < 0: up to the end tag). The token that completes an end tag is not steered any more.
struct common_think_steer_params {
    std::vector<std::vector<llama_token>> start; // any of them opens a thinking block
    std::vector<std::vector<llama_token>> end;   // any of them closes it
    int32_t n_start    = 0;
    int32_t n_deadline = -1;

    bool valid() const;
    bool operator==(const common_think_steer_params & other) const;
};

class common_think_steer {
  public:
    common_think_steer() = default;
    explicit common_think_steer(common_think_steer_params params);

    void reset();

    // LLAMA_TOKEN_NULL (a cell of an image or audio chunk) counts as a token that is part of no tag
    void accept(llama_token token);

    bool in_think() const { return thinking; }
    bool steered()  const; // the row of the last accepted token

    // steered ranges [first, last) of a token list, from its beginning
    static std::vector<std::pair<int32_t, int32_t>> ranges(const common_think_steer_params & params, const std::vector<llama_token> & tokens);

  private:
    bool completes(const std::vector<std::vector<llama_token>> & tags) const;

    common_think_steer_params params;
    std::vector<llama_token>  tail; // the newest tokens, as many as the longest tag has
    size_t  n_tail   = 0;
    bool    thinking = false;
    int64_t n_think  = 0;           // thinking tokens so far in the open block
};
