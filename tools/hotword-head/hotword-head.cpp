// llama-hotword-head: build a hot-word LM-head side file (HOTWORD-ROWS).
//
// Picks the K most frequent token ids of one or more token-id streams (raw little-endian int32, e.g. a calibration
// pack) and stores the LM-head rows of those tokens, taken from a high-precision source GGUF (BF16/F16/F32/Q8_0),
// as Q8_0. The model file is not touched. At run time LLAMA_HEAD_HOTWORD=<side file> computes these K logits from
// the Q8_0 rows and writes them over the same logits of the file's own head (src/llama-hotword.cpp). Q8_0 and I32
// are existing types: no new tensor or file type.
//
// Side file: tensors output_hot.weight (Q8_0 [n_embd, K]) and output_hot.ids (I32 [K], ascending token ids);
// KV hotword.* records the mode, K, the source tensor and the count source (files, token count, FNV-1a hash) so the
// file can be rebuilt bit for bit from the same inputs.
//
// --random SEED picks K random ids (below the largest counted id + 1) instead of the most frequent ones: a same-bytes
// control that runs the same code path.

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static void usage(const char * argv0) {
    fprintf(stderr,
            "usage: %s --src SRC.gguf --ids TOKENS.i32 [--ids ...] --k N --out HOT.gguf\n"
            "          [--tensor NAME] [--random SEED] [--dump COUNTS.tsv]\n"
            "  --src     GGUF with the LM head at high precision (BF16/F16/F32/Q8_0)\n"
            "  --tensor  head tensor name (default output.weight, then token_embd.weight for tied heads)\n"
            "  --ids     raw int32 token ids; counts are summed over all files\n"
            "  --k       number of hot rows (any value >= 1)\n"
            "  --random  same-bytes control: K random ids instead of the most frequent\n"
            "  --dump    write rank, id, count, cumulative share of the selection\n", argv0);
}

static uint64_t fnv1a(uint64_t h, const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

int main(int argc, char ** argv) {
    std::string src, out, tensor, dump;
    std::vector<std::string> ids_files;
    int64_t k = 0;
    long long seed = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { usage(argv[0]); exit(1); }
            return argv[++i];
        };
        if      (a == "--src")    src = next();
        else if (a == "--out")    out = next();
        else if (a == "--tensor") tensor = next();
        else if (a == "--ids")    ids_files.push_back(next());
        else if (a == "--k")      k = atoll(next());
        else if (a == "--random") seed = atoll(next());
        else if (a == "--dump")   dump = next();
        else { usage(argv[0]); return 1; }
    }
    if (src.empty() || out.empty() || ids_files.empty() || k < 1 || (seed != -1 && seed < 0)) {
        usage(argv[0]);
        return 1;
    }

    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file(src.c_str(), gp);
    if (!g) {
        fprintf(stderr, "error: cannot read %s\n", src.c_str());
        return 1;
    }
    if (tensor.empty()) {
        tensor = gguf_find_tensor(g, "output.weight") >= 0 ? "output.weight" : "token_embd.weight";
    }
    const int64_t tid = gguf_find_tensor(g, tensor.c_str());
    ggml_tensor * head = tid >= 0 ? ggml_get_tensor(meta, tensor.c_str()) : nullptr;
    if (!head || ggml_n_dims(head) != 2) {
        fprintf(stderr, "error: %s has no 2-D tensor %s\n", src.c_str(), tensor.c_str());
        return 1;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(head->type);
    if (head->type != GGML_TYPE_BF16 && head->type != GGML_TYPE_F16 && head->type != GGML_TYPE_F32 &&
            head->type != GGML_TYPE_Q8_0) {
        fprintf(stderr, "error: %s is %s; the hot rows need a BF16/F16/F32/Q8_0 source\n", tensor.c_str(), ggml_type_name(head->type));
        return 1;
    }
    const int64_t n_embd = head->ne[0];
    const int64_t n_rows = head->ne[1];
    if (n_embd % 32 != 0) {
        fprintf(stderr, "error: n_embd %" PRId64 " is not a multiple of 32 (Q8_0 block)\n", n_embd);
        return 1;
    }

    // token counts over the id streams
    std::vector<uint64_t> count(n_rows, 0);
    uint64_t n_tok = 0, n_bad = 0, h = 1469598103934665603ull;
    int64_t max_id = -1;
    std::vector<int32_t> buf(1 << 20);
    for (const auto & f : ids_files) {
        FILE * fp = fopen(f.c_str(), "rb");
        if (!fp) {
            fprintf(stderr, "error: cannot read %s\n", f.c_str());
            return 1;
        }
        size_t n;
        while ((n = fread(buf.data(), sizeof(int32_t), buf.size(), fp)) > 0) {
            h = fnv1a(h, buf.data(), n*sizeof(int32_t));
            for (size_t i = 0; i < n; ++i) {
                const int32_t id = buf[i];
                if (id < 0 || id >= n_rows) { ++n_bad; continue; }
                ++count[id];
                max_id = std::max<int64_t>(max_id, id);
            }
            n_tok += n;
        }
        fclose(fp);
    }
    if (max_id < 0) {
        fprintf(stderr, "error: no token id in range [0, %" PRId64 ")\n", n_rows);
        return 1;
    }
    const int64_t n_pick_from = max_id + 1;
    if (k > n_pick_from) {
        fprintf(stderr, "error: --k %" PRId64 " exceeds the %" PRId64 " candidate ids\n", k, n_pick_from);
        return 1;
    }

    // selection: most frequent first (ties: lower id), or K uniform random ids for the control
    std::vector<int32_t> order(n_pick_from);
    std::iota(order.begin(), order.end(), 0);
    if (seed < 0) {
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return count[a] > count[b]; });
    } else {
        std::mt19937_64 rng((uint64_t) seed);
        for (int64_t i = 0; i < k; ++i) {
            const int64_t j = i + (int64_t) (rng() % (uint64_t) (n_pick_from - i));
            std::swap(order[i], order[j]);
        }
    }
    std::vector<int32_t> sel(order.begin(), order.begin() + k);
    uint64_t covered = 0;
    for (int32_t id : sel) covered += count[id];
    const double coverage = n_tok ? (double) covered / (double) (n_tok - n_bad) : 0.0;
    if (!dump.empty()) {
        FILE * fd = fopen(dump.c_str(), "w");
        if (!fd) { fprintf(stderr, "error: cannot write %s\n", dump.c_str()); return 1; }
        fprintf(fd, "rank\tid\tcount\tcum_share\n");
        uint64_t cum = 0;
        for (int64_t r = 0; r < k; ++r) {
            cum += count[sel[r]];
            fprintf(fd, "%" PRId64 "\t%d\t%" PRIu64 "\t%.6f\n", r, sel[r], count[sel[r]], (double) cum / (double) (n_tok - n_bad));
        }
        fclose(fd);
    }
    std::sort(sel.begin(), sel.end());

    // rows -> f32 -> Q8_0
    const size_t src_row = ggml_row_size(head->type, n_embd);
    const size_t q8_row  = ggml_row_size(GGML_TYPE_Q8_0, n_embd);
    ggml_init_params ip = { /*.mem_size =*/ 4*ggml_tensor_overhead() + q8_row*k + sizeof(int32_t)*k + 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, k);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, k);
    ggml_set_name(w, "output_hot.weight");
    ggml_set_name(ids, "output_hot.ids");
    memcpy(ids->data, sel.data(), sizeof(int32_t)*k);

    FILE * fs = fopen(src.c_str(), "rb");
    if (!fs) { fprintf(stderr, "error: cannot open %s\n", src.c_str()); return 1; }
    const size_t base = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tid);
    std::vector<uint8_t> raw(src_row);
    std::vector<float> f32(n_embd);
    for (int64_t r = 0; r < k; ++r) {
        const uint64_t off = (uint64_t) base + (uint64_t) sel[r] * src_row;
#ifdef _WIN32
        const bool seek_ok = _fseeki64(fs, (long long) off, SEEK_SET) == 0;
#else
        const bool seek_ok = fseeko(fs, (off_t) off, SEEK_SET) == 0;
#endif
        if (!seek_ok || fread(raw.data(), 1, src_row, fs) != src_row) {
            fprintf(stderr, "error: short read of row %d\n", sel[r]);
            return 1;
        }
        if (head->type == GGML_TYPE_F32) {
            memcpy(f32.data(), raw.data(), src_row);
        } else {
            tr->to_float(raw.data(), f32.data(), n_embd);
        }
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f32.data(), (char *) w->data + (size_t) r * q8_row, 0, 1, n_embd, nullptr);
    }
    fclose(fs);

    char hs[24];
    snprintf(hs, sizeof(hs), "%016" PRIx64, h);
    std::string files;
    for (const auto & f : ids_files) files += (files.empty() ? "" : ",") + f;
    gguf_context * go = gguf_init_empty();
    gguf_set_val_str(go, "hotword.mode", seed < 0 ? "frequency" : "random");
    gguf_set_val_i64(go, "hotword.seed", seed);
    gguf_set_val_u32(go, "hotword.k", (uint32_t) k);
    gguf_set_val_u32(go, "hotword.n_embd", (uint32_t) n_embd);
    gguf_set_val_u32(go, "hotword.n_rows", (uint32_t) n_rows);
    gguf_set_val_str(go, "hotword.source", src.c_str());
    gguf_set_val_str(go, "hotword.source_tensor", tensor.c_str());
    gguf_set_val_str(go, "hotword.source_type", ggml_type_name(head->type));
    gguf_set_val_str(go, "hotword.ids_files", files.c_str());
    gguf_set_val_u64(go, "hotword.ids_tokens", n_tok);
    gguf_set_val_str(go, "hotword.ids_fnv1a", hs);
    gguf_set_val_f32(go, "hotword.coverage", (float) coverage);
    gguf_add_tensor(go, w);
    gguf_add_tensor(go, ids);
    const std::string tmp = out + ".tmp";
    if (!gguf_write_to_file(go, tmp.c_str(), false)) {
        fprintf(stderr, "error: cannot write %s\n", out.c_str());
        return 1;
    }
#ifdef _WIN32
    remove(out.c_str());
#endif
    if (rename(tmp.c_str(), out.c_str()) != 0) {
        fprintf(stderr, "error: cannot write %s\n", out.c_str());
        return 1;
    }
    printf("hotword-head: %s K=%" PRId64 " from %s %s (%s, %" PRId64 " x %" PRId64 "), %" PRIu64 " counted tokens"
           " (%" PRIu64 " out of range, fnv1a %s), coverage %.4f, %.2f MiB Q8_0 -> %s\n",
           seed < 0 ? "frequency" : "random", k, src.c_str(), tensor.c_str(), ggml_type_name(head->type), n_embd, n_rows,
           n_tok, n_bad, hs, coverage, q8_row*k/1048576.0, out.c_str());
    gguf_free(go);
    gguf_free(g);
    ggml_free(ctx);
    ggml_free(meta);
    return 0;
}
