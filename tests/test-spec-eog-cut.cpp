// common_speculative_cut_after_eog: a draft ends at its first end-of-generation token (the server cuts every draft so
// before it is verified; nothing after the token can be kept).

#include "speculative.h"

#include <cstdio>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

using draft_q_t = std::vector<std::vector<llama_token_data>>;

static draft_q_t make_q(size_t n) {
    draft_q_t q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i].push_back({ (llama_token) i, 0.0f, 1.0f });
    }
    return q;
}

int main() {
    const auto is_eog = [](llama_token t) { return t == 2 || t == 7; };

    { // an EOG in the middle: kept, everything after it dropped, q follows
        llama_tokens d = { 10, 11, 2, 12, 13 };
        draft_q_t q = make_q(d.size());
        CHECK(common_speculative_cut_after_eog(d, q, is_eog) == 2, "two removed");
        CHECK((d == llama_tokens{ 10, 11, 2 }), "cut after the EOG");
        CHECK(q.size() == 3 && q[2][0].id == 2, "q cut with the draft");
    }
    { // the first EOG decides, also when another follows
        llama_tokens d = { 7, 2, 7 };
        draft_q_t q = make_q(d.size());
        CHECK(common_speculative_cut_after_eog(d, q, is_eog) == 2, "first EOG");
        CHECK((d == llama_tokens{ 7 }) && q.size() == 1, "only the first EOG left");
    }
    { // EOG last, no EOG, empty draft: unchanged
        llama_tokens d = { 10, 11, 2 };
        draft_q_t q = make_q(d.size());
        CHECK(common_speculative_cut_after_eog(d, q, is_eog) == 0 && d.size() == 3 && q.size() == 3, "EOG last");
        llama_tokens d2 = { 10, 11, 12 };
        CHECK(common_speculative_cut_after_eog(d2, q, is_eog) == 0 && d2.size() == 3, "no EOG");
        llama_tokens d3;
        draft_q_t q3;
        CHECK(common_speculative_cut_after_eog(d3, q3, is_eog) == 0 && d3.empty(), "empty draft");
    }
    { // q shorter than the draft (drafters without candidates): left as it is when it already fits
        llama_tokens d = { 10, 2, 11, 12, 13 };
        draft_q_t q;
        CHECK(common_speculative_cut_after_eog(d, q, is_eog) == 3 && d.size() == 2 && q.empty(), "empty q");
        llama_tokens d2 = { 10, 11, 12, 2, 13 };
        draft_q_t q2 = make_q(2);
        CHECK(common_speculative_cut_after_eog(d2, q2, is_eog) == 1 && d2.size() == 4 && q2.size() == 2, "short q");
    }

    if (g_failures) {
        fprintf(stderr, "test-spec-eog-cut: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test-spec-eog-cut: OK\n");
    return 0;
}
