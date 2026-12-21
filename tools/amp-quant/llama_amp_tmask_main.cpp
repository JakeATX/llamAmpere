// llama-amp-tmask (EXTREV-MTOKLOSS): inspect a masked calibration file and export agent-token scoring inputs.
// Loads the model VOCAB ONLY (no weights), tokenizes the file exactly like llama-amp-cal --tmask does, prints the
// model-written share, and with --out-prefix writes, per session, the token ids and the logit-position mask that
// llama-kld-depth reads (KLD_INPUT_IDS / KLD_SCORE_MASK), so KLD can be scored at model-written positions only.

#include "amp_tmask.h"

#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static void usage(const char * prog) {
    printf("Usage: %s --vocab <model.gguf> -f <masked.txt> [--out-prefix <P>] [--max-sessions <N>]\n\n"
           "  --vocab <gguf>      any GGUF of the target model; only its tokenizer is loaded (vocab_only)\n"
           "  -f <txt>            masked calibration / eval text from tools/amp-quant/tmask_build.py\n"
           "  --out-prefix <P>    write P.sNNNN.i32 (int32 token ids), P.sNNNN.agent.u8 (1 = logits at this position\n"
           "                      predict a model-written token; use as KLD_SCORE_MASK, or score all positions and pass\n"
           "                      it to tmask_score.py) and P.manifest.tsv\n"
           "  --max-sessions <N>  export at most N sessions (default: all)\n",
           prog);
}

static bool write_bytes(const std::string & path, const void * data, size_t n) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char *>(data), (std::streamsize) n);
    return (bool) f;
}

int main(int argc, char ** argv) {
    std::string vocab_path, text_path, out_prefix;
    long max_sessions = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else if (a == "--vocab" && i + 1 < argc)        vocab_path = argv[++i];
        else if ((a == "-f" || a == "--file") && i + 1 < argc) text_path = argv[++i];
        else if (a == "--out-prefix" && i + 1 < argc)   out_prefix = argv[++i];
        else if (a == "--max-sessions" && i + 1 < argc) max_sessions = std::strtol(argv[++i], nullptr, 10);
        else { fprintf(stderr, "ERROR: unknown or incomplete argument '%s'\n", a.c_str()); usage(argv[0]); return 2; }
    }
    if (vocab_path.empty() || text_path.empty()) { usage(argv[0]); return 2; }

    std::string text;
    {
        std::ifstream tf(text_path, std::ios::binary);
        if (!tf) { fprintf(stderr, "ERROR: cannot open '%s'\n", text_path.c_str()); return 2; }
        text.assign(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>());
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only   = true;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(vocab_path.c_str(), mp);
    if (!model) { fprintf(stderr, "ERROR: cannot load vocab from '%s'\n", vocab_path.c_str()); return 3; }

    amp::AmpTmaskCorpus c;
    std::string err;
    if (!amp::amp_tmask_tokenize_corpus_vocab(llama_model_get_vocab(model), text, c, &err)) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        llama_model_free(model);
        return 4;
    }
    const amp::AmpTmaskStats st = amp::amp_tmask_stats(c);
    printf("sessions=%llu tokens=%llu model_written=%llu (%.2f%%) spans=%llu\n",
           (unsigned long long) st.n_docs, (unsigned long long) st.n_tokens, (unsigned long long) st.n_target,
           100.0 * st.target_frac, (unsigned long long) st.n_spans);

    int rc = 0;
    if (!out_prefix.empty()) {
        std::ofstream man(out_prefix + ".manifest.tsv", std::ios::trunc);
        man << "session\tn_tokens\tn_scored_agent\tagent_frac\tids\tmask\n";
        const size_t n_exp = (max_sessions >= 0) ? std::min<size_t>((size_t) max_sessions, c.docs.size()) : c.docs.size();
        for (size_t d = 0; d < n_exp; ++d) {
            char tag[32];
            std::snprintf(tag, sizeof(tag), ".s%04zu", d);
            const std::string p_ids  = out_prefix + tag + ".i32";
            const std::string p_mask = out_prefix + tag + ".agent.u8";
            const std::vector<uint8_t> lm = amp::amp_tmask_logit_mask(c.docs_tgt[d]);
            static_assert(sizeof(llama_token) == 4, "llama_token must be int32");
            if (!write_bytes(p_ids, c.docs[d].data(), c.docs[d].size() * sizeof(llama_token)) ||
                !write_bytes(p_mask, lm.data(), lm.size())) {
                fprintf(stderr, "ERROR: write failed for session %zu\n", d);
                rc = 5;
                break;
            }
            const uint64_t ns = amp::amp_tmask_count(lm, 0, lm.size());
            man << d << "\t" << c.docs[d].size() << "\t" << ns << "\t"
                << (c.docs[d].empty() ? 0.0 : (double) ns / (double) c.docs[d].size()) << "\t" << p_ids << "\t" << p_mask << "\n";
        }
        if (!man) rc = 5;
        if (rc == 0) printf("wrote %zu session(s) to %s.*\n", n_exp, out_prefix.c_str());
    }
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
