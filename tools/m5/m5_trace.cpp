// llama-m5-trace: which routed experts does each token use, per layer, on real prompts.
//
// Works through the normal runtime (any MoE model that names its router output "ffn_moe_topk-<layer>"; for
// NemoChonk that needs lane M5-PORT to have landed). It decodes with the real sampler, so the access order is
// the order a user would produce, and writes
//   <prefix>.counts_all.tsv      layer expert count      (prefill + decode)
//   <prefix>.counts_decode.tsv   layer expert count      (decode only; what the expert cache lives on)
//   <prefix>.seq                 access sequence, see below
//   <prefix>.meta.txt            layers, experts, used per token, prompts, tokens
// Sequence file: "M5TRACE1" u32 n_layers u32 n_used u32 n_expert u32 layer_id[n_layers], then one record per token:
//   u8 phase (0 prefill, 1 decode)  u8 0  u16 prompt_id  u16 expert_id[n_layers * n_used]   (layer order as in the header)
//
// Environment (same style as llama-kld-depth):
//   M5_PROMPTS  file of prompts separated by a line containing only =====  (already chat-formatted text)
//   M5_OUT      output prefix
//   M5_GEN      tokens to decode per prompt (default 256)      M5_TEMP (default 1.0)   M5_SEED (default 1234)
//   M5_EXPERTS  override of the routed expert count (default: <arch>.expert_count from the GGUF)
// Normal flags: -m model -c ctx -b batch -ub ubatch -ngl ... (common flags).
//
// UNCOMPILED beyond `g++ -fsyntax-only` until the coordinator arranges a build.

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

struct Trace {
    std::map<int, int>                 slot_of;       // layer id -> slot, in order of first sight
    std::vector<int>                   layer_ids;     // slot -> layer id
    std::vector<std::vector<int32_t>>  pending;       // [slot] expert ids of the tokens of the current llama_decode
    std::vector<int32_t>               scratch;
    int                                n_used = 0;
};

bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    static const char pre[] = "ffn_moe_topk-";
    if (std::strncmp(t->name, pre, sizeof(pre) - 1) != 0) return false;
    char * end = nullptr;
    const long layer = std::strtol(t->name + sizeof(pre) - 1, &end, 10);
    if (end == t->name + sizeof(pre) - 1 || (*end != '\0' && *end != ' ')) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_I32 || t->ne[0] <= 0 || t->ne[1] <= 0) return true;
    auto * tr = static_cast<Trace *>(ud);
    const size_t nb = ggml_nbytes(t);
    tr->scratch.resize(nb / sizeof(int32_t));
    ggml_backend_tensor_get(t, tr->scratch.data(), 0, nb);
    auto it = tr->slot_of.find((int) layer);
    if (it == tr->slot_of.end()) {
        it = tr->slot_of.emplace((int) layer, (int) tr->layer_ids.size()).first;
        tr->layer_ids.push_back((int) layer);
        tr->pending.emplace_back();
    }
    tr->n_used = (int) t->ne[0];
    auto & dst = tr->pending[(size_t) it->second];
    for (int64_t tok = 0; tok < t->ne[1]; ++tok) {
        for (int64_t k = 0; k < t->ne[0]; ++k) {
            const char * p = reinterpret_cast<const char *>(tr->scratch.data()) + (size_t) tok * t->nb[1] + (size_t) k * t->nb[0];
            dst.push_back(*reinterpret_cast<const int32_t *>(p));
        }
    }
    return true;
}

int env_int(const char * k, int d) { const char * v = std::getenv(k); return (v && *v) ? std::atoi(v) : d; }

} // namespace

int main(int argc, char ** argv) {
    common_params params;
    params.n_ctx = 8192; params.n_batch = 512; params.n_ubatch = 512; // all rows are output rows while tracing: n_batch x vocab floats of logits
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) return 1;
    common_init();

    const char * env_prompts = std::getenv("M5_PROMPTS");
    const char * env_out     = std::getenv("M5_OUT");
    if (!env_prompts || !env_out) { fprintf(stderr, "M5_PROMPTS and M5_OUT are required\n"); return 1; }
    const int   n_gen = env_int("M5_GEN", 256);
    const int   seed  = env_int("M5_SEED", 1234);
    const float temp  = std::getenv("M5_TEMP") ? (float) std::atof(std::getenv("M5_TEMP")) : 1.0f;

    std::vector<std::string> prompts;
    {
        std::ifstream f(env_prompts);
        if (!f) { fprintf(stderr, "cannot read %s\n", env_prompts); return 1; }
        std::string line, cur;
        while (std::getline(f, line)) {
            if (line == "=====") { if (!cur.empty()) prompts.push_back(cur); cur.clear(); }
            else cur += line + "\n";
        }
        if (!cur.empty()) prompts.push_back(cur);
    }
    if (prompts.empty()) { fprintf(stderr, "no prompts in %s\n", env_prompts); return 1; }

    Trace tr;
    params.cb_eval           = cb_eval;
    params.cb_eval_user_data = &tr;
    params.warmup            = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    int n_expert = env_int("M5_EXPERTS", 0);
    if (n_expert <= 0) {
        char arch[128] = {}, key[192], val[64] = {};
        if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0) {
            std::snprintf(key, sizeof(key), "%s.expert_count", arch);
            if (llama_model_meta_val_str(model, key, val, sizeof(val)) > 0) n_expert = std::atoi(val);
        }
    }
    if (n_expert <= 0) { fprintf(stderr, "expert count unknown: set M5_EXPERTS\n"); return 1; }

    const std::string prefix = env_out;
    std::ofstream seq(prefix + ".seq", std::ios::binary | std::ios::trunc);
    if (!seq) { fprintf(stderr, "cannot write %s.seq (does the directory exist?)\n", prefix.c_str()); return 1; }
    bool header_done = false;
    std::vector<std::vector<int64_t>> cnt_all, cnt_dec; // [slot][expert]

    auto flush_decode = [&](int n_tok, bool decode_phase, int prompt_id) {
        const int n_layers = (int) tr.layer_ids.size();
        if (n_layers == 0 || tr.n_used <= 0) {
            fprintf(stderr, "no router output was seen: the graph has no tensor named ffn_moe_topk-<layer> (not an MoE model, or the arch does not name its router output)\n");
            std::exit(3);
        }
        if (header_done && (int) cnt_all.size() != n_layers) {
            fprintf(stderr, "the set of traced layers changed after the header was written (%zu -> %d)\n", cnt_all.size(), n_layers);
            std::exit(3);
        }
        for (const auto & p : tr.pending) {
            if ((int) p.size() != n_tok * tr.n_used) { fprintf(stderr, "router trace incomplete: %zu entries for %d tokens x %d\n", p.size(), n_tok, tr.n_used); std::exit(3); }
        }
        // slots are numbered in order of first sight; the header lists layers sorted, so map sorted order -> slot
        std::vector<int> order((size_t) n_layers);
        for (int i = 0; i < n_layers; ++i) order[(size_t) i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return tr.layer_ids[(size_t) a] < tr.layer_ids[(size_t) b]; });
        if (!header_done) {
            seq.write("M5TRACE1", 8);
            const uint32_t h[3] = { (uint32_t) n_layers, (uint32_t) tr.n_used, (uint32_t) n_expert };
            seq.write(reinterpret_cast<const char *>(h), sizeof(h));
            for (int s : order) { const uint32_t id = (uint32_t) tr.layer_ids[(size_t) s]; seq.write(reinterpret_cast<const char *>(&id), 4); }
            cnt_all.assign((size_t) n_layers, std::vector<int64_t>((size_t) n_expert, 0));
            cnt_dec = cnt_all;
            header_done = true;
        }
        for (int tok = 0; tok < n_tok; ++tok) {
            const uint8_t ph[2] = { (uint8_t) (decode_phase ? 1 : 0), 0 };
            const uint16_t pid = (uint16_t) prompt_id;
            seq.write(reinterpret_cast<const char *>(ph), 2);
            seq.write(reinterpret_cast<const char *>(&pid), 2);
            for (int oi = 0; oi < n_layers; ++oi) {
                const auto & p = tr.pending[(size_t) order[(size_t) oi]];
                for (int k = 0; k < tr.n_used; ++k) {
                    const int32_t e = p[(size_t) tok * (size_t) tr.n_used + (size_t) k];
                    if (e < 0 || e >= n_expert) { fprintf(stderr, "router returned expert id %d outside [0, %d)\n", (int) e, n_expert); std::exit(3); }
                    const uint16_t e16 = (uint16_t) e;
                    seq.write(reinterpret_cast<const char *>(&e16), 2);
                    if (e >= 0 && e < n_expert) { cnt_all[(size_t) oi][(size_t) e]++; if (decode_phase) cnt_dec[(size_t) oi][(size_t) e]++; }
                }
            }
        }
        for (auto & p : tr.pending) p.clear();
    };

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(20));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist((uint32_t) seed));

    llama_batch batch = llama_batch_init(params.n_batch, 0, 1);
    uint64_t n_prefill = 0, n_decode = 0;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> toks = common_tokenize(ctx, prompts[pi], /*add_special=*/true, /*parse_special=*/true);
        if ((int) toks.size() + n_gen > (int) params.n_ctx) { fprintf(stderr, "prompt %zu: %zu tokens + %d decode > context %d\n", pi, toks.size(), n_gen, (int) params.n_ctx); return 1; }
        int pos = 0;
        while (pos < (int) toks.size()) {
            const int n = std::min<int>((int) toks.size() - pos, params.n_batch);
            common_batch_clear(batch);
            // Every row is an output row. With final-token-only outputs the graph gathers rows BEFORE the last layer's FFN (as
            // qwen3moe does), so the last router would see 1 token while the others see n and the trace would be incomplete.
            for (int i = 0; i < n; ++i) common_batch_add(batch, toks[(size_t) pos + i], pos + i, { 0 }, true);
            if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed (prefill)\n"); return 1; }
            flush_decode(n, /*decode_phase=*/false, (int) pi);
            pos += n; n_prefill += (uint64_t) n;
        }
        llama_token last = llama_sampler_sample(smpl, ctx, -1);
        for (int g = 0; g < n_gen; ++g) {
            if (llama_vocab_is_eog(vocab, last)) break;
            common_batch_clear(batch);
            common_batch_add(batch, last, pos, { 0 }, true);
            if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed (decode)\n"); return 1; }
            flush_decode(1, /*decode_phase=*/true, (int) pi);
            ++pos; ++n_decode;
            last = llama_sampler_sample(smpl, ctx, -1);
        }
        fprintf(stderr, "prompt %zu/%zu: %zu prompt tokens, decoded so far %llu\n", pi + 1, prompts.size(), toks.size(), (unsigned long long) n_decode);
    }
    seq.close();
    if (!header_done || !seq) { fprintf(stderr, "trace failed: %s\n", header_done ? "could not write the sequence file" : "no tokens were traced"); return 3; }

    std::vector<int> sorted_ids = tr.layer_ids;
    std::sort(sorted_ids.begin(), sorted_ids.end());
    auto write_counts = [&](const std::string & path, const std::vector<std::vector<int64_t>> & c) {
        std::ofstream o(path, std::ios::trunc);
        if (!o) { fprintf(stderr, "cannot write %s\n", path.c_str()); std::exit(3); }
        o << "# layer\texpert\tcount\n";
        for (size_t oi = 0; oi < c.size(); ++oi) for (int e = 0; e < n_expert; ++e) o << sorted_ids[oi] << '\t' << e << '\t' << c[oi][(size_t) e] << '\n';
    };
    write_counts(prefix + ".counts_all.tsv", cnt_all);
    write_counts(prefix + ".counts_decode.tsv", cnt_dec);
    if (n_decode == 0) fprintf(stderr, "WARNING: no decode tokens were traced (counts_decode.tsv is all zero)\n");
    std::ofstream meta(prefix + ".meta.txt", std::ios::trunc);
    meta << "layers " << sorted_ids.size() << "\nexperts " << n_expert << "\nused_per_token " << tr.n_used << "\nprompts " << prompts.size()
         << "\nprefill_tokens " << n_prefill << "\ndecode_tokens " << n_decode << "\ntemp " << temp << "\nseed " << seed << "\n";
    meta.close();
    if (!meta) { fprintf(stderr, "cannot write %s.meta.txt\n", prefix.c_str()); return 3; }
    fprintf(stderr, "wrote %s.{seq,counts_all.tsv,counts_decode.tsv,meta.txt}: %zu layers, %llu prefill + %llu decode tokens\n", prefix.c_str(), sorted_ids.size(),
            (unsigned long long) n_prefill, (unsigned long long) n_decode);
    llama_batch_free(batch);
    llama_sampler_free(smpl);
    return 0;
}
