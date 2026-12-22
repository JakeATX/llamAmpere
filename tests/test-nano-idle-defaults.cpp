// CPU test for the NANOSPD IDLE flags in common/arch-defaults.cpp (default off):
//   LLAMA_NANO_KVPAD_AUTO=1  -> one-slot nemochonk gets LLAMA_NK_KV_PAD=4096 (LLAMA_NK_KV_PAD_MIN left unset)
//   LLAMA_NANO_DA_ANYCTX=1   -> no reserved-context bound on the paired draft-ahead trio (CUDA only; a CPU build never sets the trio)
// Flag unset: none of these variables is touched.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "arch-defaults.h"
#include "common.h"
#include "gguf.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef _WIN32
#include <unistd.h>
#endif

int main() {
#ifdef _WIN32
    return 0;
#else
    char path[] = "/tmp/test-arch-nemochonk-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    {
        auto * metadata = gguf_init_empty();
        gguf_set_val_str(metadata, "general.architecture", "nemochonk");
        gguf_set_val_u32(metadata, "nemochonk.block_count", 2);
        assert(gguf_write_to_file(metadata, path, true));
        gguf_free(metadata);
    }
    const char * keys[] = { "LLAMA_NK_KV_PAD", "LLAMA_NK_KV_PAD_MIN", "LLAMA_NANO_KVPAD_AUTO", "LLAMA_NANO_DA_ANYCTX",
        "LLAMA_MTP_DRAFT_AHEAD", "LLAMA_MTP_AHEAD_EXACT_PQ", "LLAMA_MTP_GPU_VERIFY", "LLAMA_MTP_AUTO_CTX_MAX" };
    auto clear_keys = [&]() {
        for (const char * k : keys) {
            common_set_env(k, "");
        }
        common_arch_defaults_rearm();
    };
    auto unset = [](const char * k) {
        const char * v = std::getenv(k);
        return v == nullptr || v[0] == '\0';
    };

    // flag unset: follows the one-card CUDA default
    clear_keys();
    {
        common_params p;
        p.model.path  = path;
        p.n_parallel  = 1;
        p.n_ctx       = 524288;
        common_arch_defaults_apply(p);
        // the kernel set (and with it the coarse pad) is on by default only with one sm_80+ CUDA card
        assert(unset("LLAMA_NK_KV_PAD") == unset("LLAMA_NANO_KVPAD_AUTO") && unset("LLAMA_NK_KV_PAD_MIN"));
        assert(unset("LLAMA_MTP_DRAFT_AHEAD") && unset("LLAMA_MTP_AUTO_CTX_MAX"));
    }
    // KVPAD on, one slot: both set
    clear_keys();
    common_set_env("LLAMA_NANO_KVPAD_AUTO", "1");
    {
        common_params p;
        p.model.path  = path;
        p.n_parallel  = 1;
        common_arch_defaults_apply(p);
        printf("KVPAD on, np 1: LLAMA_NK_KV_PAD=%s LLAMA_NK_KV_PAD_MIN=%s (empty = unset)\n", common_get_env("LLAMA_NK_KV_PAD").c_str(), common_get_env("LLAMA_NK_KV_PAD_MIN").c_str());
        assert(common_get_env("LLAMA_NK_KV_PAD") == "4096");
        assert(unset("LLAMA_NK_KV_PAD_MIN"));   // the 4,096 used-cell floor stays: short prompts keep the dense path
    }
    // KVPAD on, two slots: untouched
    clear_keys();
    common_set_env("LLAMA_NANO_KVPAD_AUTO", "1");
    {
        common_params p;
        p.model.path  = path;
        p.n_parallel  = 2;
        common_arch_defaults_apply(p);
        assert(unset("LLAMA_NK_KV_PAD") && unset("LLAMA_NK_KV_PAD_MIN"));
    }
    // KVPAD on, user value wins
    clear_keys();
    common_set_env("LLAMA_NANO_KVPAD_AUTO", "1");
    common_set_env("LLAMA_NK_KV_PAD", "1024");
    {
        common_params p;
        p.model.path  = path;
        p.n_parallel  = 1;
        common_arch_defaults_apply(p);
        assert(common_get_env("LLAMA_NK_KV_PAD") == "1024");
    }
    // DA_ANYCTX helper follows the flag
    clear_keys();
    assert(!common_arch_nano_da_anyctx());
    common_set_env("LLAMA_NANO_DA_ANYCTX", "1");
    assert(common_arch_nano_da_anyctx());
    common_set_env("LLAMA_NANO_DA_ANYCTX", "0");
    assert(!common_arch_nano_da_anyctx());
    // KVPAD =0: off
    clear_keys();
    common_set_env("LLAMA_NANO_KVPAD_AUTO", "0");
    {
        common_params p;
        p.model.path  = path;
        p.n_parallel  = 1;
        common_arch_defaults_apply(p);
        assert(unset("LLAMA_NK_KV_PAD"));
    }
    clear_keys();
    unlink(path);
    printf("test-nano-idle-defaults: PASS\n");
    return 0;
#endif
}
