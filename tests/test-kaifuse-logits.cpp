// [KAIFUSE] Full-logit dump for the R1 identity check on a real model (needs -m, so not a ctest entry).
// For each width: prefills the first half of a fixed token sequence in one batch (ubatch 64 in the width-64 pass, else
// one ubatch), then teacher-forces the rest one token at a time (width-64 pass) or at decode widths 1, 2, 3, 4, 5 and 8
// (the MTP verify widths), with a new context each pass. Writes one line per logit row to OUT: width, position, FNV-1a 64 of the row's float32 bytes,
// and the argmax. Run once with LLAMA_KAIFUSE=0 and once with the default, then compare the two files (cmp): equal
// hashes = bit-identical logits.
// usage: test-kaifuse-logits MODEL OUT [n_tokens=256]
// --onegraph reads whitespace-separated token IDs for the 97638-token prompt and a fixed continuation.
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    const bool onegraph = argc >= 4 && std::strcmp(argv[3], "--onegraph") == 0;
    if (argc < 3 || (onegraph && argc != 5)) {
        std::fprintf(stderr, "usage: %s MODEL OUT [n_tokens | --onegraph TOKENS]\n", argv[0]);
        return 2;
    }
    constexpr int prompt = 97638;
    constexpr int context = 104448;
    std::vector<llama_token> toks;
    if (onegraph) {
        const char * enabled = std::getenv("LLAMA_MOE_ONEGRAPH");
        if (!enabled || std::strcmp(enabled, "1") != 0) {
            std::fprintf(stderr, "--onegraph requires LLAMA_MOE_ONEGRAPH=1\n");
            return 2;
        }
        std::ifstream input(argv[4]);
        while (input >> std::ws && !input.eof()) {
            llama_token token;
            if (!(input >> token) || token < 0 || toks.size() >= context) {
                return 2;
            }
            toks.push_back(token);
        }
        if (input.bad() || toks.size() < prompt + 36) {
            std::fprintf(stderr, "expected 97638 prompt IDs and at least 36 continuation IDs\n");
            return 2;
        }
    }
    const int n_tok = onegraph ? (int) toks.size() : (argc > 3 ? std::atoi(argv[3]) : 256);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model_tensor_buft_override overrides[2] = {};
    if (onegraph) {
        if (!llama_supports_gpu_offload()) {
            std::fprintf(stderr, "--onegraph requires GPU offload\n");
            return 2;
        }
        overrides[0] = llm_ffn_exps_cpu_override();
        mp.tensor_buft_overrides = overrides;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (onegraph && *std::max_element(toks.begin(), toks.end()) >= n_vocab) {
        std::fprintf(stderr, "token ID outside model vocabulary\n");
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }
    // a deterministic token walk over ordinary ids (no special tokens)
    toks.resize(n_tok);
    uint32_t r = 20261121u;
    for (int i = 0; !onegraph && i < n_tok; ++i) {
        r = r*1664525u + 1013904223u;
        toks[i] = (llama_token) (1000 + (r >> 8) % (uint32_t) std::max(1, std::min(60000, n_vocab - 1000)));
    }
    FILE * out = std::fopen(argv[2], "w");
    if (!out) {
        return 1;
    }
    for (int width : { 64, 1, 2, 3, 4, 5, 8 }) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = onegraph ? context : 4096;
        cp.n_batch = onegraph ? 1024 : 512;
        cp.n_ubatch = onegraph ? 1024 : (width == 64 ? 64 : 512);
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            return 1;
        }
        // half the sequence as a prefill (preps of 64 rows and more at K >= 4096 exceed the cache entry size and keep
        // their pool buffers), then the rest at this width
        const int pre = onegraph ? prompt : n_tok/2;
        llama_batch b = llama_batch_init(onegraph ? 1024 : std::max(pre, 64), 0, 1);
        int pos = 0;
        auto run = [&](int n, bool all_logits) {
            b.n_tokens = n;
            for (int i = 0; i < n; ++i) {
                b.token[i] = toks[pos + i];
                b.pos[i] = pos + i;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = all_logits || i == n - 1;
            }
            if (llama_decode(ctx, b) != 0) {
                std::fprintf(stderr, "decode failed at %d\n", pos);
                std::exit(1);
            }
            for (int i = 0; i < n; ++i) {
                if (b.logits[i]) {
                    const float * l = llama_get_logits_ith(ctx, i);
                    if (!l) {
                        std::exit(1);
                    }
                    const unsigned char * p = (const unsigned char *) l;
                    uint64_t h = 14695981039346656037ULL;
                    for (size_t k = 0; k < (size_t) n_vocab*sizeof(float); ++k) {
                        h = (h ^ p[k])*1099511628211ULL;
                    }
                    int am = 0;
                    for (int k = 0; k < n_vocab; ++k) {
                        if (onegraph && !std::isfinite(l[k])) {
                            std::fprintf(stderr, "non-finite logit at position %d, token %d\n", pos + i, k);
                            std::exit(1);
                        }
                        am = l[k] > l[am] ? k : am;
                    }
                    std::fprintf(out, "%d %d %016llx %d\n", onegraph ? n : width, pos + i, (unsigned long long) h, am);
                }
            }
            pos += n;
        };
        if (onegraph) {
            while (pos < pre) {
                run(std::min(1024, pre - pos), false);
            }
            for (int step = 1; pos < n_tok; step = step % 8 + 1) {
                run(std::min(step, n_tok - pos), true);
            }
        } else {
            run(pre, false);
            const int step = width == 64 ? 1 : width;
            while (pos + step <= n_tok) {
                run(step, true);
            }
        }
        llama_batch_free(b);
        llama_free(ctx);
        if (onegraph) {
            break;
        }
        std::fprintf(stderr, "width %d: done\n", width);
    }
    const bool write_ok = std::ferror(out) == 0;
    const int close_status = std::fclose(out);
    llama_model_free(model);
    llama_backend_free();
    return write_ok && close_status == 0 ? 0 : 1;
}
