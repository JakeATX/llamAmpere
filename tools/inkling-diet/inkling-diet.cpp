// llama-inkling-diet: encode-side non-expert diet for Inkling small files (FMTBEAT-DIET, PLAN section 4 lever L2).
//
// Takes a finished small file (BASE, e.g. the S34d cut: AI experts, Q8_0 attention / token_embd / head) and writes OUT:
// every tensor byte-for-byte from BASE except the recipe's roles, which are re-quantized from the source weights (SRC,
// the truth BF16 file, same tensor names) into an existing ggml type, imatrix-weighted when an imatrix entry exists.
// No new tensor type and no runtime change: the runtime already reads any quantized attention weight and token_embd
// (host get_rows / to_float). Nothing here runs unless this tool is invoked; the recipe default is the shipped layout
// (no diet), so a run without --attn-type / --embd-type copies BASE unchanged (plus the provenance key).
//
// Roles (only tensors whose BASE type is --from, default q8_0, are re-quantized; the rest of a role is kept and listed):
//   attn : blk.N.attn_{q,k,v,output,gate,rel}.weight
//   embd : token_embd.weight
// The output head is not a role here (frequency-tiered head = separate row). Expert tensors are never touched.
// Target types: standard ggml CPU-quantizable types only. The AI / AIT families are refused (their encoder is not a CPU
// ggml_quantize_chunk; types 114-121 are out of scope for this tool).
//
// usage: llama-inkling-diet --base BASE.gguf --src SRC.gguf --out OUT.gguf [--imatrix IMAT.gguf]
//            [--attn-type q5_K] [--embd-type q4_K] [--from q8_0|any] [--threads N] [--dry-run]
//        llama-inkling-diet --verify OUT.gguf --base BASE.gguf --src SRC.gguf [--max-rel-rmse 0.08]
//   --verify: every tensor not re-quantized must be byte-identical to BASE; every re-quantized tensor must have the type
//   recorded in OUT's provenance key and dequantize to within --max-rel-rmse (relative RMS error vs SRC). rc 0 = OK.

#include "ggml.h"
#include "gguf.h"
#include "imatrix-loader.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <regex>
#include <string>
#include <thread>
#include <vector>

static const char * KV_DIET = "inkling.diet.recipe";

static bool same_ci(const char * a, const char * b) {
    for (; *a && *b; ++a, ++b) {
        if (tolower((unsigned char) *a) != tolower((unsigned char) *b)) {
            return false;
        }
    }
    return *a == *b;
}

static int seek64(FILE * f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (__int64) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

struct diet_args {
    std::string base, src, out, imatrix, verify;
    ggml_type   attn = GGML_TYPE_COUNT; // COUNT = keep
    ggml_type   embd = GGML_TYPE_COUNT;
    ggml_type   from = GGML_TYPE_Q8_0;
    bool        from_any = false;
    bool        dry_run  = false;
    int         threads  = 8;
    double      max_rel_rmse = 0.08;
};

static void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s --base BASE.gguf --src SRC.gguf --out OUT.gguf [--imatrix IMAT.gguf] [--attn-type T] [--embd-type T]\n"
        "          [--from q8_0|any] [--threads N] [--dry-run]\n"
        "       %s --verify OUT.gguf --base BASE.gguf --src SRC.gguf [--max-rel-rmse X]\n", argv0, argv0);
}

static ggml_type type_by_name(const std::string & s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * n = ggml_type_name((ggml_type) t);
        if (n != nullptr && same_ci(n, s.c_str())) {
            return (ggml_type) t;
        }
    }
    return GGML_TYPE_COUNT;
}

// standard CPU-quantizable targets only (see the header)
static bool target_ok(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q6_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q3_K: case GGML_TYPE_F16: case GGML_TYPE_BF16:
            return true;
        default:
            return false;
    }
}

static const std::regex RX_ATTN(R"(^blk\.[0-9]+\.attn_(q|k|v|output|gate|rel)\.weight$)");
static const std::regex RX_EMBD(R"(^token_embd\.weight$)");

// target type for a tensor, GGML_TYPE_COUNT = copy from BASE
static ggml_type role_target(const diet_args & a, const std::string & name, ggml_type base_type, const char ** role) {
    *role = nullptr;
    ggml_type want = GGML_TYPE_COUNT;
    if (std::regex_match(name, RX_ATTN)) {
        *role = "attn"; want = a.attn;
    } else if (std::regex_match(name, RX_EMBD)) {
        *role = "embd"; want = a.embd;
    }
    if (want == GGML_TYPE_COUNT || (!a.from_any && base_type != a.from) || base_type == want) {
        return GGML_TYPE_COUNT;
    }
    return want;
}

struct gguf_file {
    gguf_context * gg  = nullptr;
    ggml_context * ctx = nullptr; // tensor metadata (no data)
    FILE *         f   = nullptr;
    std::string    path;

    bool open(const std::string & p) {
        path = p;
        gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ &ctx };
        gg = gguf_init_from_file(p.c_str(), ip);
        f  = ggml_fopen(p.c_str(), "rb");
        if (gg == nullptr || f == nullptr) {
            fprintf(stderr, "inkling-diet: cannot open %s\n", p.c_str());
            return false;
        }
        return true;
    }
    ~gguf_file() {
        if (f)   { fclose(f); }
        if (gg)  { gguf_free(gg); }
        if (ctx) { ggml_free(ctx); }
    }
    bool read(int64_t id, std::vector<uint8_t> & buf) const {
        const size_t n   = gguf_get_tensor_size(gg, id);
        const size_t off = gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, id);
        buf.resize(n);
        return seek64(f, off) == 0 && fread(buf.data(), 1, n, f) == n;
    }
};

// SRC tensor -> f32 (F32 / F16 / BF16 / any type with to_float)
static bool src_f32(const gguf_file & src, const ggml_tensor * like, std::vector<float> & out) {
    const int64_t id = gguf_find_tensor(src.gg, ggml_get_name(like));
    if (id < 0) {
        fprintf(stderr, "inkling-diet: %s missing in SRC\n", ggml_get_name(like));
        return false;
    }
    const ggml_tensor * t = ggml_get_tensor(src.ctx, ggml_get_name(like));
    if (t == nullptr || !ggml_are_same_shape(t, like)) {
        fprintf(stderr, "inkling-diet: %s shape differs between BASE and SRC\n", ggml_get_name(like));
        return false;
    }
    std::vector<uint8_t> raw;
    if (!src.read(id, raw)) {
        fprintf(stderr, "inkling-diet: read failed for %s in SRC\n", ggml_get_name(like));
        return false;
    }
    const int64_t n = ggml_nelements(t);
    out.resize(n);
    const ggml_type ty = gguf_get_tensor_type(src.gg, id);
    if (ty == GGML_TYPE_F32) {
        memcpy(out.data(), raw.data(), n*sizeof(float));
    } else if (ty == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), out.data(), n);
    } else if (ty == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) raw.data(), out.data(), n);
    } else {
        const ggml_type_traits * tr = ggml_get_type_traits(ty);
        if (tr->to_float == nullptr) {
            fprintf(stderr, "inkling-diet: SRC type %s of %s has no to_float\n", ggml_type_name(ty), ggml_get_name(like));
            return false;
        }
        tr->to_float(raw.data(), out.data(), n);
    }
    return true;
}

static bool quantize_tensor(const diet_args & a, ggml_type ty, const std::vector<float> & x, int64_t n_per_row,
        int64_t nrows, const float * imat, std::vector<uint8_t> & q) {
    if (n_per_row % ggml_blck_size(ty) != 0) {
        return false;
    }
    if (ggml_quantize_requires_imatrix(ty) && imat == nullptr) {
        return false;
    }
    const size_t row_size = ggml_row_size(ty, n_per_row);
    q.resize(row_size*nrows);
    ggml_quantize_init(ty);
    const int nt = std::max(1, std::min<int>(a.threads, (int) nrows));
    const int64_t per = (nrows + nt - 1)/nt;
    std::vector<std::thread> th;
    std::vector<size_t> got(nt, 0);
    for (int i = 0; i < nt; ++i) {
        const int64_t r0 = i*per, r1 = std::min(nrows, r0 + per);
        if (r0 >= r1) {
            break;
        }
        th.emplace_back([&, i, r0, r1] {
            got[i] = ggml_quantize_chunk(ty, x.data(), q.data(), r0*n_per_row, r1 - r0, n_per_row, imat);
        });
    }
    for (auto & t : th) {
        t.join();
    }
    size_t total = 0;
    for (size_t g : got) {
        total += g;
    }
    return total == q.size() && ggml_validate_row_data(ty, q.data(), q.size());
}

static double rel_rmse(const std::vector<float> & ref, const std::vector<float> & y) {
    double se = 0.0, s = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) ref[i] - (double) y[i];
        se += d*d; s += (double) ref[i]*ref[i];
    }
    return s > 0.0 ? std::sqrt(se/s) : std::sqrt(se);
}

static int run_diet(const diet_args & a) {
    gguf_file base, src;
    if (!base.open(a.base) || !src.open(a.src)) {
        return 1;
    }
    for (ggml_type t : { a.attn, a.embd }) {
        if (t != GGML_TYPE_COUNT && !target_ok(t)) {
            fprintf(stderr, "inkling-diet: target type %s refused (standard CPU-quantizable types only; AI/AIT types and "
                            "types 114-121 are not available to this tool)\n", ggml_type_name(t));
            return 1;
        }
    }
    std::map<std::string, std::vector<float>> imat;
    if (!a.imatrix.empty()) {
        common_imatrix im;
        if (!common_imatrix_load(a.imatrix, im)) {
            fprintf(stderr, "inkling-diet: cannot load imatrix %s\n", a.imatrix.c_str());
            return 1;
        }
        for (const auto & [name, e] : im.entries) {
            if (e.counts.size() != 1 || e.sums.empty()) {
                continue; // non-expert roles only: one matrix per entry
            }
            const int64_t ne0 = (int64_t) e.sums.size();
            std::vector<float> v(ne0, 1.0f);
            const float c = (float) e.counts[0];
            for (int64_t i = 0; i < ne0; ++i) {
                if (c > 0.0f) {
                    v[i] = e.sums[i]/c;
                } else if (im.is_legacy) {
                    v[i] = e.sums[i];
                }
                if (!std::isfinite(v[i])) {
                    fprintf(stderr, "inkling-diet: non-finite imatrix value in %s\n", name.c_str());
                    return 1;
                }
            }
            imat[name] = std::move(v);
        }
        if (imat.empty()) {
            fprintf(stderr, "inkling-diet: imatrix %s has no usable single-matrix entries\n", a.imatrix.c_str());
            return 1;
        }
    }

    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, base.gg);
    if (gguf_get_alignment(base.gg) != gguf_get_alignment(out)) {
        gguf_set_val_u32(out, GGUF_KEY_GENERAL_ALIGNMENT, (uint32_t) gguf_get_alignment(out));
    }
    const int64_t n_t = gguf_get_n_tensors(base.gg);
    std::vector<ggml_type> tgt(n_t, GGML_TYPE_COUNT);
    std::string recipe;
    size_t bytes_in = 0, bytes_out = 0;
    int n_diet = 0, n_kept_role = 0, n_imat = 0;
    for (int64_t i = 0; i < n_t; ++i) {
        const char * name = gguf_get_tensor_name(base.gg, i);
        const ggml_tensor * t = ggml_get_tensor(base.ctx, name);
        gguf_add_tensor(out, t);
        const ggml_type bt = gguf_get_tensor_type(base.gg, i);
        const char * role = nullptr;
        tgt[i] = role_target(a, name, bt, &role);
        bytes_in += gguf_get_tensor_size(base.gg, i);
        if (tgt[i] != GGML_TYPE_COUNT) {
            if (t->ne[0] % ggml_blck_size(tgt[i]) != 0) {
                fprintf(stderr, "inkling-diet: %s ne0 %lld not a multiple of %s blocks: kept\n", name, (long long) t->ne[0],
                        ggml_type_name(tgt[i]));
                tgt[i] = GGML_TYPE_COUNT;
                n_kept_role++;
            } else {
                gguf_set_tensor_type(out, name, tgt[i]);
                n_diet++;
                recipe += std::string(recipe.empty() ? "" : ",") + name + "=" + ggml_type_name(tgt[i]);
            }
        } else if (role != nullptr) {
            n_kept_role++;
            printf("KEEP %s (%s, base type %s)\n", name, role, ggml_type_name(bt));
        }
        bytes_out += tgt[i] == GGML_TYPE_COUNT ? gguf_get_tensor_size(base.gg, i) : ggml_row_size(tgt[i], t->ne[0])*(ggml_nelements(t)/t->ne[0]);
    }
    gguf_set_val_str(out, KV_DIET, recipe.c_str());
    printf("PLAN %d tensors re-quantized, %d role tensors kept, bytes %zu -> %zu (%+.1f MB)\n", n_diet, n_kept_role,
           bytes_in, bytes_out, ((double) bytes_out - (double) bytes_in)/1e6);
    if (a.dry_run) {
        gguf_free(out);
        return 0;
    }

    FILE * fo = ggml_fopen((a.out + ".tmp").c_str(), "wb");
    if (fo == nullptr) {
        fprintf(stderr, "inkling-diet: cannot write %s.tmp\n", a.out.c_str());
        gguf_free(out);
        return 1;
    }
    std::vector<uint8_t> meta(gguf_get_meta_size(out));
    gguf_get_meta_data(out, meta.data());
    bool ok = fwrite(meta.data(), 1, meta.size(), fo) == meta.size();
    const size_t align = gguf_get_alignment(out);
    std::vector<uint8_t> buf;
    std::vector<float> x;
    for (int64_t i = 0; ok && i < n_t; ++i) {
        const char * name = gguf_get_tensor_name(base.gg, i);
        const ggml_tensor * t = ggml_get_tensor(base.ctx, name);
        if (tgt[i] == GGML_TYPE_COUNT) {
            ok = base.read(i, buf);
        } else {
            const auto it = imat.find(name);
            const float * im = it != imat.end() && (int64_t) it->second.size() == t->ne[0] ? it->second.data() : nullptr;
            n_imat += im != nullptr;
            ok = src_f32(src, t, x) && quantize_tensor(a, tgt[i], x, t->ne[0], ggml_nelements(t)/t->ne[0], im, buf);
            printf("DIET %s %s -> %s%s\n", name, ggml_type_name(gguf_get_tensor_type(base.gg, i)), ggml_type_name(tgt[i]),
                   im ? " (imatrix)" : "");
        }
        ok = ok && buf.size() == gguf_get_tensor_size(out, i) && fwrite(buf.data(), 1, buf.size(), fo) == buf.size();
        const size_t pad = GGML_PAD(buf.size(), align) - buf.size();
        static const uint8_t zeros[64] = {0};
        for (size_t p = pad; ok && p > 0; p -= std::min<size_t>(p, sizeof(zeros))) {
            ok = fwrite(zeros, 1, std::min<size_t>(p, sizeof(zeros)), fo) == std::min<size_t>(p, sizeof(zeros));
        }
        if (!ok) {
            fprintf(stderr, "inkling-diet: failed at %s\n", name);
        }
    }
    ok = fclose(fo) == 0 && ok;
    gguf_free(out);
    if (!ok) {
        remove((a.out + ".tmp").c_str());
        return 1;
    }
#ifdef _WIN32
    remove(a.out.c_str());
#endif
    if (rename((a.out + ".tmp").c_str(), a.out.c_str()) != 0) {
        fprintf(stderr, "inkling-diet: cannot rename %s.tmp to %s\n", a.out.c_str(), a.out.c_str());
        remove((a.out + ".tmp").c_str());
        return 1;
    }
    printf("DONE %s: %d re-quantized (%d with imatrix), %zu bytes\n", a.out.c_str(), n_diet, n_imat, bytes_out);
    return 0;
}

static int run_verify(const diet_args & a) {
    gguf_file o, base, src;
    if (!o.open(a.verify) || !base.open(a.base) || !src.open(a.src)) {
        return 1;
    }
    const int64_t kid = gguf_find_key(o.gg, KV_DIET);
    if (kid < 0 || gguf_get_kv_type(o.gg, kid) != GGUF_TYPE_STRING) {
        fprintf(stderr, "VERIFY FAIL: no string %s key\n", KV_DIET);
        return 1;
    }
    int fails = 0, n_same = 0, n_diet = 0;
    std::map<std::string, std::string> recipe;
    {
        const std::string r = gguf_get_val_str(o.gg, kid);
        size_t p = 0;
        while (p < r.size()) {
            size_t c = r.find(',', p);
            if (c == std::string::npos) { c = r.size(); }
            const std::string item = r.substr(p, c - p);
            const size_t eq = item.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= item.size()) {
                fprintf(stderr, "VERIFY FAIL: malformed %s entry '%s'\n", KV_DIET, item.c_str()); fails++;
            } else {
                recipe[item.substr(0, eq)] = item.substr(eq + 1);
            }
            p = c + 1;
        }
    }
    const int64_t n_t = gguf_get_n_tensors(base.gg);
    for (int64_t k = 0; k < gguf_get_n_kv(base.gg); ++k) {
        const char * key = gguf_get_key(base.gg, k);
        const int64_t ok = gguf_find_key(o.gg, key);
        if (ok < 0 || gguf_get_kv_type(o.gg, ok) != gguf_get_kv_type(base.gg, k)) {
            fprintf(stderr, "VERIFY FAIL: metadata key %s missing or retyped in OUT\n", key); fails++;
        }
    }
    if (gguf_get_n_kv(o.gg) != gguf_get_n_kv(base.gg) + (gguf_find_key(base.gg, KV_DIET) < 0 ? 1 : 0)) {
        fprintf(stderr, "VERIFY FAIL: OUT has %lld metadata keys, BASE %lld (+1 expected for %s unless BASE has it)\n", (long long) gguf_get_n_kv(o.gg),
                (long long) gguf_get_n_kv(base.gg), KV_DIET); fails++;
    }
    double worst = 0.0;
    std::vector<uint8_t> bo, bb;
    std::vector<float> x, y;
    if (gguf_get_n_tensors(o.gg) != n_t) {
        fprintf(stderr, "VERIFY FAIL: tensor count %lld vs %lld\n", (long long) gguf_get_n_tensors(o.gg), (long long) n_t);
        return 1;
    }
    for (int64_t i = 0; i < n_t; ++i) {
        const char * name = gguf_get_tensor_name(base.gg, i);
        const int64_t oi = gguf_find_tensor(o.gg, name);
        if (oi < 0) { fprintf(stderr, "VERIFY FAIL: %s missing\n", name); fails++; continue; }
        const ggml_tensor * t  = ggml_get_tensor(base.ctx, name);
        const ggml_tensor * to = ggml_get_tensor(o.ctx, name);
        if (t == nullptr || to == nullptr || !ggml_are_same_shape(to, t)) {
            fprintf(stderr, "VERIFY FAIL: %s shape differs from BASE\n", name); fails++;
            continue;
        }
        const auto it = recipe.find(name);
        if (it == recipe.end()) {
            if (!o.read(oi, bo) || !base.read(i, bb) || bo != bb || gguf_get_tensor_type(o.gg, oi) != gguf_get_tensor_type(base.gg, i)) {
                fprintf(stderr, "VERIFY FAIL: %s not byte-identical to BASE\n", name); fails++;
            } else {
                n_same++;
            }
            continue;
        }
        if (!std::regex_match(name, RX_ATTN) && !std::regex_match(name, RX_EMBD)) {
            fprintf(stderr, "VERIFY FAIL: %s listed in %s but is not an attention / token_embd role\n", name, KV_DIET); fails++;
            continue;
        }
        const ggml_type ty = gguf_get_tensor_type(o.gg, oi);
        const ggml_type_traits * tr = ggml_get_type_traits(ty);
        if (!target_ok(ty) || tr->to_float == nullptr || !same_ci(ggml_type_name(ty), it->second.c_str()) || !o.read(oi, bo) || !src_f32(src, t, x)) {
            fprintf(stderr, "VERIFY FAIL: %s type %s (recipe %s) or read\n", name, ggml_type_name(ty), it->second.c_str()); fails++;
            continue;
        }
        y.resize(x.size());
        tr->to_float(bo.data(), y.data(), (int64_t) y.size());
        const double e = rel_rmse(x, y);
        worst = std::max(worst, e);
        n_diet++;
        if (!(e <= a.max_rel_rmse)) {
            fprintf(stderr, "VERIFY FAIL: %s rel RMSE %.4f > %.4f\n", name, e, a.max_rel_rmse); fails++;
        }
    }
    for (const auto & kv : recipe) {
        if (gguf_find_tensor(base.gg, kv.first.c_str()) < 0) {
            fprintf(stderr, "VERIFY FAIL: %s in %s does not exist in BASE\n", kv.first.c_str(), KV_DIET); fails++;
        }
    }
    printf("VERIFY %s: %d byte-identical, %d re-quantized (worst rel RMSE %.4f), %d failures\n", fails ? "FAIL" : "OK", n_same,
           n_diet, worst, fails);
    return fails ? 1 : 0;
}

int main(int argc, char ** argv) {
    diet_args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) { usage(argv[0]); exit(2); }
            return argv[++i];
        };
        if      (k == "--base")    { a.base = val(); }
        else if (k == "--src")     { a.src = val(); }
        else if (k == "--out")     { a.out = val(); }
        else if (k == "--imatrix") { a.imatrix = val(); }
        else if (k == "--verify")  { a.verify = val(); }
        else if (k == "--threads") { a.threads = std::max(1, atoi(val().c_str())); }
        else if (k == "--max-rel-rmse") { a.max_rel_rmse = atof(val().c_str()); }
        else if (k == "--dry-run") { a.dry_run = true; }
        else if (k == "--attn-type" || k == "--embd-type" || k == "--from") {
            const std::string v = val();
            if (k == "--from" && same_ci(v.c_str(), "any")) { a.from_any = true; continue; }
            const ggml_type t = type_by_name(v);
            if (t == GGML_TYPE_COUNT) { fprintf(stderr, "inkling-diet: unknown type %s\n", v.c_str()); return 2; }
            if (k == "--from") { a.from_any = false; a.from = t; }
            else { (k == "--attn-type" ? a.attn : a.embd) = t; }
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (!a.verify.empty()) {
        return a.base.empty() || a.src.empty() ? (usage(argv[0]), 2) : run_verify(a);
    }
    if (a.base.empty() || a.src.empty() || (a.out.empty() && !a.dry_run)) {
        usage(argv[0]);
        return 2;
    }
    return run_diet(a);
}
