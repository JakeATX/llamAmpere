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
#include "gguf.h"
#include "m5_gate.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

struct Trace {
    std::map<int, int>                 slot_of;       // layer id -> slot, in order of first sight
    std::vector<int>                   layer_ids;     // slot -> layer id
    std::vector<std::vector<int32_t>>  pending;       // [slot] expert ids of the tokens of the current llama_decode
    std::vector<std::vector<float>>    pending_w;     // [slot] final gate weights, same order as pending (ffn_moe_weighted-<layer>)
    uint64_t                           gate_unmatched = 0; // weighted multiplies with no matching ids
    std::vector<int32_t>               scratch;
    int                                n_used = 0;
};

bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    static const char pre_w[] = "ffn_moe_weighted-";
    if (std::strncmp(t->name, pre_w, sizeof(pre_w) - 1) == 0) {
        char * wend = nullptr;
        const long wl = std::strtol(t->name + sizeof(pre_w) - 1, &wend, 10);
        if (wend == t->name + sizeof(pre_w) - 1 || (*wend != '\0' && *wend != ' ')) return false;
        if (ask) return true;
        auto * tr = static_cast<Trace *>(ud);
        const ggml_tensor * wt = (t->src[1] && t->src[1]->ne[0] == 1) ? t->src[1] : ((t->src[0] && t->src[0]->ne[0] == 1) ? t->src[0] : nullptr);
        auto it = tr->slot_of.find((int) wl);
        if (!wt || wt->type != GGML_TYPE_F32 || it == tr->slot_of.end() || wt->ne[3] != 1) { ++tr->gate_unmatched; return true; }
        auto & ids = tr->pending[(size_t) it->second];
        auto & wv  = tr->pending_w[(size_t) it->second];
        const size_t n = (size_t) (wt->ne[1] * wt->ne[2]);
        if (ids.size() < wv.size() + n) { ++tr->gate_unmatched; return true; }
        std::vector<char> buf(ggml_nbytes(wt));
        ggml_backend_tensor_get(wt, buf.data(), 0, buf.size());
        for (int64_t tok = 0; tok < wt->ne[2]; ++tok)
            for (int64_t k = 0; k < wt->ne[1]; ++k) {
                float f; std::memcpy(&f, buf.data() + (size_t) tok * wt->nb[2] + (size_t) k * wt->nb[1], sizeof(float));
                wv.push_back(f);
            }
        return true;
    }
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
        tr->pending_w.emplace_back();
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


// Which layers does the GGUF say have routed experts, and how many experts does a token use? (item 43: the layer set must come
// from the model inventory, not from whichever callbacks happened to fire.) MTP / nextn layers are not routed by a trunk decode.
bool expected_routed_layers(const std::string & path, std::set<int> & layers, int & n_mtp_layers, int & topk, std::string & err) {
    layers.clear(); n_mtp_layers = 0; topk = 0;
    std::vector<std::string> files = { path };
    int64_t block_count = -1, n_nextn = 0;
    for (size_t fi = 0; fi < files.size(); ++fi) {
        gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
        gguf_context * gf = gguf_init_from_file(files[fi].c_str(), gp);
        if (!gf) { err = "cannot read GGUF '" + files[fi] + "'"; return false; }
        auto kv_i = [&](const std::string & k, int64_t & dst) {
            const int64_t id = gguf_find_key(gf, k.c_str());
            if (id < 0) return;
            const gguf_type kt = gguf_get_kv_type(gf, id);
            if (kt == GGUF_TYPE_UINT32) dst = (int64_t) gguf_get_val_u32(gf, id);
            else if (kt == GGUF_TYPE_INT32) dst = (int64_t) gguf_get_val_i32(gf, id);
            else if (kt == GGUF_TYPE_UINT16) dst = (int64_t) gguf_get_val_u16(gf, id);
        };
        const int64_t ak = gguf_find_key(gf, "general.architecture");
        if (ak >= 0 && gguf_get_kv_type(gf, ak) == GGUF_TYPE_STRING) {
            const std::string arch = gguf_get_val_str(gf, ak);
            if (fi == 0) {
                kv_i(arch + ".block_count", block_count);
                kv_i(arch + ".nextn_predict_layers", n_nextn);
                int64_t u = 0; kv_i(arch + ".expert_used_count", u); topk = (int) u;
                int64_t sc = 1; kv_i("split.count", sc);
                if (sc > 1) {
                    std::vector<char> pb(path.size() + 64, '\0'), sb(path.size() + 128, '\0');
                    int64_t sn = 0; kv_i("split.no", sn);
                    if (llama_split_prefix(pb.data(), pb.size(), path.c_str(), (int) sn, (int) sc) > 0)
                        for (int64_t si = 0; si < sc; ++si)
                            if (si != sn && llama_split_path(sb.data(), sb.size(), pb.data(), (int) si, (int) sc) > 0) files.emplace_back(sb.data());
                }
            }
        }
        const int64_t nt = gguf_get_n_tensors(gf);
        for (int64_t i = 0; i < nt; ++i) {
            const std::string nm = gguf_get_tensor_name(gf, i);
            if (nm.rfind("blk.", 0) != 0 || nm.find("_exps.weight") == std::string::npos) continue;
            const long l = std::strtol(nm.c_str() + 4, nullptr, 10);
            if (n_nextn > 0 && block_count > 0 && l >= block_count - n_nextn) { ++n_mtp_layers; continue; }
            layers.insert((int) l);
        }
        gguf_free(gf);
    }
    if (layers.empty()) { err = "the GGUF lists no routed expert tensors (blk.N.*_exps.weight)"; return false; }
    if (topk <= 0) { err = "the GGUF has no <arch>.expert_used_count"; return false; }
    return true;
}

// 64-bit FNV-1a of a file (sequence checksum recorded in the manifest)
bool file_fnv64(const std::string & path, uint64_t & h) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    h = M5_FNV64_BASIS;
    std::vector<char> buf(1 << 20);
    while (f) {
        f.read(buf.data(), (std::streamsize) buf.size());
        h = m5_fnv64_update(h, buf.data(), (size_t) f.gcount());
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
    std::set<int> exp_layers; int exp_mtp = 0, exp_topk = 0;
    {
        std::string gerr;
        if (!expected_routed_layers(params.model.path, exp_layers, exp_mtp, exp_topk, gerr)) { fprintf(stderr, "ERROR: %s\n", gerr.c_str()); return 1; }
        fprintf(stderr, "[m5-trace] expected from the GGUF: %zu routed layers, %d experts used per token (%d MTP/nextn routed tensors are not traced)\n", exp_layers.size(), exp_topk, exp_mtp);
    }

    const std::string prefix = env_out;
    // One writer per output prefix (exclusive lock file, removed at exit) and unique temp names, so two traces can never mix temporaries.
    static std::string g_lock_path;
    g_lock_path = prefix + ".lock";
    {
        FILE * lf = std::fopen(g_lock_path.c_str(), "wx");
        if (!lf) { fprintf(stderr, "another trace owns the prefix '%s' (lock file %s exists; delete it if that run died)\n", prefix.c_str(), g_lock_path.c_str()); return 1; }
        std::fclose(lf);
        std::atexit([] { std::remove(g_lock_path.c_str()); });
    }
    const std::string tsfx = ".tmp." + std::to_string(std::random_device{}());
    std::ofstream seq(prefix + ".seq" + tsfx, std::ios::binary | std::ios::trunc);
    if (!seq) { fprintf(stderr, "cannot write %s.seq (does the directory exist?)\n", prefix.c_str()); return 1; }
    bool header_done = false;
    std::vector<M5GateTally> cnt_all, cnt_dec; // [layer in sorted order] hits + gate mass per expert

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
        for (size_t si = 0; si < tr.pending_w.size(); ++si) {
            if (tr.pending_w[si].size() != tr.pending[si].size()) {
                fprintf(stderr, "gate-weight trace incomplete for layer %d: %zu weights for %zu routed ids (no ffn_moe_weighted-%d multiply seen, or its shape differs)\n",
                        tr.layer_ids[si], tr.pending_w[si].size(), tr.pending[si].size(), tr.layer_ids[si]);
                std::exit(3);
            }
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
            cnt_all.assign((size_t) n_layers, M5GateTally{});
            for (auto & c : cnt_all) c.init(n_expert);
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
                }
                const auto & pw = tr.pending_w[(size_t) order[(size_t) oi]];
                cnt_all[(size_t) oi].add(p.data() + (size_t) tok * (size_t) tr.n_used, pw.data() + (size_t) tok * (size_t) tr.n_used, tr.n_used, 1);
                if (decode_phase) cnt_dec[(size_t) oi].add(p.data() + (size_t) tok * (size_t) tr.n_used, pw.data() + (size_t) tok * (size_t) tr.n_used, tr.n_used, 1);
            }
        }
        for (auto & p : tr.pending) p.clear();
        for (auto & p : tr.pending_w) p.clear();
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

    // ---- completeness: the traced layers, top-k and per-layer / per-phase event totals must match the model inventory ----
    {
        int n_bad = 0;
        std::set<int> got(sorted_ids.begin(), sorted_ids.end());
        for (int l : exp_layers) if (!got.count(l)) { fprintf(stderr, "ERROR: routed layer %d never produced ffn_moe_topk-%d: the trace does not cover it\n", l, l); ++n_bad; }
        for (int l : got) if (!exp_layers.count(l)) { fprintf(stderr, "ERROR: traced layer %d is not a routed layer of the GGUF\n", l); ++n_bad; }
        if (tr.n_used != exp_topk) { fprintf(stderr, "ERROR: traced %d experts per token, GGUF says %d\n", tr.n_used, exp_topk); ++n_bad; }
        if (tr.gate_unmatched) { fprintf(stderr, "ERROR: %llu gate-weight multiplies had no matching routed ids\n", (unsigned long long) tr.gate_unmatched); ++n_bad; }
        for (size_t oi = 0; oi < cnt_all.size(); ++oi) {
            const uint64_t want_all = (n_prefill + n_decode) * (uint64_t) tr.n_used, want_dec = n_decode * (uint64_t) tr.n_used;
            if (cnt_all[oi].events != want_all) { fprintf(stderr, "ERROR: layer %d: %llu routed events over prefill+decode, expected %llu (tokens x top-k)\n", sorted_ids[oi], (unsigned long long) cnt_all[oi].events, (unsigned long long) want_all); ++n_bad; }
            if (cnt_dec[oi].events != want_dec) { fprintf(stderr, "ERROR: layer %d: %llu routed events in decode, expected %llu (tokens x top-k)\n", sorted_ids[oi], (unsigned long long) cnt_dec[oi].events, (unsigned long long) want_dec); ++n_bad; }
            if (cnt_all[oi].nonfinite || cnt_all[oi].out_of_range) { fprintf(stderr, "ERROR: layer %d: %llu non-finite gate weights, %llu out-of-range expert ids\n", sorted_ids[oi], (unsigned long long) cnt_all[oi].nonfinite, (unsigned long long) cnt_all[oi].out_of_range); ++n_bad; }
            if (!(cnt_all[oi].total_sum() > 0.0)) { fprintf(stderr, "ERROR: layer %d: zero gate mass\n", sorted_ids[oi]); ++n_bad; }
        }
        if (n_bad) { fprintf(stderr, "trace REFUSED (%d problems); nothing was published, %s.seq%s left for inspection\n", n_bad, prefix.c_str(), tsfx.c_str()); return 3; }
    }

    uint64_t seq_fnv = 0;
    if (!file_fnv64(prefix + ".seq" + tsfx, seq_fnv)) { fprintf(stderr, "cannot checksum %s.seq%s\n", prefix.c_str(), tsfx.c_str()); return 3; }
    uint64_t model_bytes = 0;
    { std::ifstream mf(params.model.path, std::ios::binary | std::ios::ate); if (mf) model_bytes = (uint64_t) mf.tellg(); }
    auto write_counts = [&](const std::string & path, const std::vector<M5GateTally> & c, const char * phase, uint64_t n_tok) {
        std::ofstream o(path + tsfx, std::ios::trunc);
        if (!o) { fprintf(stderr, "cannot write %s%s\n", path.c_str(), tsfx.c_str()); std::exit(3); }
        o << "# m5trace counts v2 phase " << phase << " tokens " << n_tok << " topk " << tr.n_used << " experts " << n_expert << " layers " << c.size() << "\n";
        o << "# layer\texpert\tcount\tgate_sum\tgate_sq   (gate = final normalised+scaled router weight, original expert ids)\n";
        char b[64];
        for (size_t oi = 0; oi < c.size(); ++oi) for (int e = 0; e < n_expert; ++e) {
            o << sorted_ids[oi] << '\t' << e << '\t' << c[oi].hits[(size_t) e];
            std::snprintf(b, sizeof(b), "\t%.9g\t%.9g\n", c[oi].sum[(size_t) e], c[oi].sq[(size_t) e]);
            o << b;
        }
        o.flush();
        if (!o) { fprintf(stderr, "write to %s%s failed\n", path.c_str(), tsfx.c_str()); std::exit(3); }
    };
    write_counts(prefix + ".counts_all.tsv", cnt_all, "all", n_prefill + n_decode);
    write_counts(prefix + ".counts_decode.tsv", cnt_dec, "decode", n_decode);
    if (n_decode == 0) fprintf(stderr, "WARNING: no decode tokens were traced (counts_decode.tsv is all zero)\n");
    {
        std::ofstream meta(prefix + ".meta.txt" + tsfx, std::ios::trunc);
        meta << "layers " << sorted_ids.size() << "\nexperts " << n_expert << "\nused_per_token " << tr.n_used << "\nprompts " << prompts.size()
             << "\nprefill_tokens " << n_prefill << "\ndecode_tokens " << n_decode << "\ntemp " << temp << "\nseed " << seed
             << "\nmodel_path " << params.model.path << "\nmodel_bytes " << model_bytes << "\nseq_fnv64 " << seq_fnv << "\n";
        meta.flush();
        if (!meta) { fprintf(stderr, "cannot write %s.meta.txt%s\n", prefix.c_str(), tsfx.c_str()); return 3; }
    }
    {   // publish: the manifest is removed first and written LAST, so a failure part-way leaves no manifest rather than new counts next to an old sequence
        namespace fsx = std::filesystem;
        std::error_code ec;
        fsx::remove(prefix + ".manifest", ec);
        if (fsx::exists(prefix + ".manifest")) { fprintf(stderr, "cannot remove the old manifest %s.manifest (%s); refusing to publish over it\n", prefix.c_str(), ec.message().c_str()); return 3; }
        std::string manifest = "m5trace-manifest 1\n";
        for (const char * ext : { ".counts_all.tsv", ".counts_decode.tsv", ".meta.txt", ".seq" }) {
            const std::string fin = prefix + ext, tmp = fin + tsfx;
            const std::string ml = m5_manifest_line(std::string(ext).substr(1), tmp);
            if (ml.empty()) { fprintf(stderr, "cannot checksum %s\n", tmp.c_str()); return 3; }
            manifest += ml;
            fsx::rename(tmp, fin, ec);   // replaces an existing file on POSIX and Windows
            if (ec) { fprintf(stderr, "cannot publish %s: %s\n", fin.c_str(), ec.message().c_str()); return 3; }
        }
        const std::string mtmp = prefix + ".manifest" + tsfx;
        { std::ofstream mo(mtmp, std::ios::trunc); mo << manifest; mo.flush(); if (!mo) { fprintf(stderr, "cannot write the manifest\n"); return 3; } }
        fsx::rename(mtmp, prefix + ".manifest", ec);
        if (ec) { fprintf(stderr, "cannot publish the manifest: %s\n", ec.message().c_str()); return 3; }
    }
    fprintf(stderr, "wrote %s.{seq,counts_all.tsv,counts_decode.tsv,meta.txt}: %zu layers, %llu prefill + %llu decode tokens\n", prefix.c_str(), sorted_ids.size(),
            (unsigned long long) n_prefill, (unsigned long long) n_decode);
    llama_batch_free(batch);
    llama_sampler_free(smpl);
    return 0;
}
