// VISSPEC-DRAFT (common/visspec.h): the keep-the-drafter decision. With the flag off nothing is kept, whatever else holds.

#include "visspec.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>

int main() {
    for (int media = 0; media < 2; ++media) {
        for (int jump = 0; jump < 2; ++jump) {
            for (int sj = 0; sj < 2; ++sj) {
                assert(!common_visspec_keep_drafter(false, media, jump, sj)); // flag off: today's mute, always
                const bool keep = common_visspec_keep_drafter(true, media, jump, sj);
                assert(keep == (media && jump && !sj));
            }
        }
    }
    // the env switch is read once; unset (the test environment) means off
    if (!std::getenv("LLAMA_VISSPEC_DRAFT")) {
        assert(!common_visspec_draft_enabled());
    }
    printf("test-visspec: ok\n");
    return 0;
}
