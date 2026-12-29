// [HEADTIERS] Fast native C++/CUDA frequency-tiered output head splitter.
//
// Splits `output.weight` into 1..3 frequency-ordered tiers (`output_tier0..2`) plus `output_tier_map` (I32 [n_vocab]),
// copying every other tensor and KV entry unchanged. Supports:
//   - Scalar types: F32, F16, BF16, Q8_0, Q6_K, Q5_1, Q5_0, Q4_1, Q4_0, Q4_K, same
//   - Slab/trellis types (CUDA-accelerated when built with GGML_USE_CUDA):
//       AIT4_U2_512, AIT3_U2_512, AIT2_U2_512, AIF35_V3, AIF25_V3, AIF175_U2
//
// Muse Glimmer 1.5-30B target recipe (vocab=202,048, n_embd=6,656):
//   --tiers AIT4_U2_512:65536,AIF175_U2   -> 209.6 + 192.6 + 0.8 = 403.0 MiB (2.495 bpw)
//   --tiers Q4_0:65536,AIF175_U2          -> 234.0 + 192.6 + 0.8 = 427.4 MiB (2.646 bpw)
//
// Frequency ordering:
//   - --counts <ids1.txt> [<ids2.txt> ...] : token-id lists from `llama-tokenize -m MODEL -f CORPUS --ids`
//     (use balanced non-eval EN+code+common JP+CN corpora; NEVER count eval sets such as E21).
//   - --balanced-vocab : builds a deterministic, non-eval balanced EN + code + common JP (Kana + CJK) + CN
//     vocab priority directly from the GGUF's tokenizer.ggml.tokens (can be combined with --counts to ensure
//     unseen common EN/code/JP/CN tokens still outrank rare tail tokens).

#include "ai4_v3_encode.h"
#include "amp_aif175.h"
#include "amp_mckp_alloc.h"
#include "ggml.h"
#include "ggml-ai4-decode.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

static void print_usage(const char * prog) {
    fprintf(stderr,
            "Usage: %s <in.gguf> <out.gguf> --tiers <TYPE[:N],...> [--counts <ids1.txt> ...] [--balanced-vocab] [--dry-run] [--cpu-only]\n"
            "\n"
            "  --tiers SPEC       1..3 comma-separated tiers: TYPE[:N], last tier takes the rest.\n"
            "                     N = integer row count or float fraction < 1 (rounded to multiple of 16 for slab types).\n"
            "                     Scalar types: same, F32, F16, BF16, Q8_0, Q6_K, Q5_1, Q5_0, Q4_1, Q4_0, Q4_K\n"
            "                     Slab types:   AIT4_U2_512, AIT3_U2_512, AIT2_U2_512, AIF35_V3, AIF25_V3, AIF175_U2\n"
            "  --counts FILES...  Token-id files from `llama-tokenize --ids` (balanced non-eval corpus; NEVER eval sets)\n"
            "  --balanced-vocab   Score tokens by balanced non-eval EN+code+common JP+CN tokenizer script priority\n"
            "  --dry-run          Print exact tier sizes, MiB, and bpw without writing output\n"
            "  --cpu-only         Force CPU encoders for trellis/slab tiers\n",
            prog);
}

static bool is_slab_tier_type(ggml_type t) {
    return t == GGML_TYPE_AIF175_U2 || ai4_v3_is_v3_type(t);
}

static ggml_type parse_tier_type(const std::string & raw, ggml_type head_type) {
    std::string s;
    for (char c : raw) s.push_back((char) std::tolower((unsigned char) c));
    if (s == "same") return head_type;
    if (s == "f32")  return GGML_TYPE_F32;
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q6_k") return GGML_TYPE_Q6_K;
    if (s == "q5_1") return GGML_TYPE_Q5_1;
    if (s == "q5_0") return GGML_TYPE_Q5_0;
    if (s == "q4_1") return GGML_TYPE_Q4_1;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "q4_k") return GGML_TYPE_Q4_K;
    const ggml_type v3 = ai4_v3_parse_type(s.c_str());
    if (v3 != GGML_TYPE_COUNT) return v3;
    return GGML_TYPE_COUNT;
}

struct TierSpec {
    ggml_type type = GGML_TYPE_COUNT;
    int64_t   rows = 0;
};

static bool parse_tiers_spec(const std::string & spec, int64_t n_vocab, ggml_type head_type,
                             std::vector<TierSpec> & out, std::string & err) {
    out.clear();
    std::vector<std::string> parts;
    {
        std::stringstream ss(spec);
        std::string item;
        while (std::getline(ss, item, ',')) parts.push_back(item);
    }
    if (parts.empty() || parts.size() > 3) {
        err = "--tiers requires 1 to 3 comma-separated tiers";
        return false;
    }
    int64_t used = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto pos = parts[i].find(':');
        const std::string tname = (pos == std::string::npos) ? parts[i] : parts[i].substr(0, pos);
        const std::string nstr  = (pos == std::string::npos) ? "" : parts[i].substr(pos + 1);
        const ggml_type dt = parse_tier_type(tname, head_type);
        if (dt == GGML_TYPE_COUNT) {
            err = "unsupported tier type '" + tname + "'";
            return false;
        }
        int64_t rows = 0;
        if (i + 1 == parts.size()) {
            rows = n_vocab - used;
        } else if (nstr.empty()) {
            err = "every tier except the last requires :N";
            return false;
        } else {
            char * endp = nullptr;
            const double val = std::strtod(nstr.c_str(), &endp);
            if (!endp || *endp != '\0' || !(val > 0.0)) {
                err = "invalid row count/fraction '" + nstr + "'";
                return false;
            }
            if (val < 1.0) {
                rows = (int64_t) std::floor(val * (double) n_vocab);
                if (is_slab_tier_type(dt)) {
                    rows = (rows / 16) * 16;
                }
            } else {
                rows = (int64_t) std::llround(val);
            }
        }
        if (rows <= 0 || used + rows > n_vocab) {
            err = "tier " + std::to_string(i) + " has invalid row count " + std::to_string(rows) +
                  " (" + std::to_string(used) + " of " + std::to_string(n_vocab) + " already used)";
            return false;
        }
        out.push_back({ dt, rows });
        used += rows;
    }
    return true;
}

static bool load_token_counts(const std::vector<std::string> & paths, int64_t n_vocab,
                              std::vector<int64_t> & counts, int64_t & total_seen) {
    counts.assign((size_t) n_vocab, 0);
    total_seen = 0;
    for (const std::string & p : paths) {
        std::ifstream f(p);
        if (!f) {
            fprintf(stderr, "ERROR: cannot open counts file '%s'\n", p.c_str());
            return false;
        }
        std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const char * s = buf.c_str();
        while (*s) {
            while (*s && !std::isdigit((unsigned char) *s) && *s != '-') ++s;
            if (!*s) break;
            char * next = nullptr;
            const long long id = std::strtoll(s, &next, 10);
            if (next == s) { ++s; continue; }
            s = next;
            if (id >= 0 && id < n_vocab) {
                counts[(size_t) id] += 1;
                total_seen += 1;
            }
        }
    }
    return true;
}

// Decode next UTF-8 codepoint from s[pos..len), advancing pos.
static uint32_t next_utf8_cp(const std::string & s, size_t & pos) {
    const unsigned char c = (unsigned char) s[pos];
    if (c < 0x80u) { ++pos; return c; }
    if ((c & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        const uint32_t cp = ((uint32_t) (c & 0x1Fu) << 6) | ((uint32_t) ((unsigned char) s[pos + 1] & 0x3Fu));
        pos += 2;
        return cp;
    }
    if ((c & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        const uint32_t cp = ((uint32_t) (c & 0x0Fu) << 12) |
                            ((uint32_t) ((unsigned char) s[pos + 1] & 0x3Fu) << 6) |
                            ((uint32_t) ((unsigned char) s[pos + 2] & 0x3Fu));
        pos += 3;
        return cp;
    }
    if ((c & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        const uint32_t cp = ((uint32_t) (c & 0x07u) << 18) |
                            ((uint32_t) ((unsigned char) s[pos + 1] & 0x3Fu) << 12) |
                            ((uint32_t) ((unsigned char) s[pos + 2] & 0x3Fu) << 6) |
                            ((uint32_t) ((unsigned char) s[pos + 3] & 0x3Fu));
        pos += 4;
        return cp;
    }
    ++pos;
    return 0xFFFDu;
}

// Deterministic balanced non-eval EN + code + common JP + CN vocab priority from tokenizer.ggml.tokens.
// Earlier BPE merge IDs naturally correlate with corpus frequency; combining merge-rank decay with balanced
// script quotas keeps English, code punctuation/identifiers, Hiragana/Katakana, and common CJK in the hot tier
// while pushing rare/obscure/unused tail tokens to the cold 1.75-bit tier.
static std::vector<double> build_balanced_vocab_scores(const gguf_context * gf, int64_t n_vocab) {
    std::vector<double> scores((size_t) n_vocab, 0.0);
    const int64_t tok_key = gguf_find_key(gf, "tokenizer.ggml.tokens");
    const int64_t n_arr   = (tok_key >= 0) ? (int64_t) gguf_get_arr_n(gf, tok_key) : 0;

    for (int64_t id = 0; id < n_vocab; ++id) {
        // BPE merge rank prior (lower id => earlier merge => higher frequency across training mix).
        const double rank_prior = 1.0 / (1.0 + (double) id / 8192.0);
        if (tok_key < 0 || id >= n_arr) {
            scores[(size_t) id] = rank_prior;
            continue;
        }
        const char * raw = gguf_get_arr_str(gf, tok_key, (size_t) id);
        const std::string tok = raw ? raw : "";

        bool has_ascii_alnum = false, has_code_punct = false, has_kana = false, has_cjk = false, has_other = false;
        size_t pos = 0;
        while (pos < tok.size()) {
            const uint32_t cp = next_utf8_cp(tok, pos);
            if (cp == 0x0120u || cp == 0x2581u || cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
                has_code_punct = true; // GPT-2 'Ġ', SentencePiece '▁', whitespace
            } else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9') || cp == '_') {
                has_ascii_alnum = true;
            } else if (cp >= 0x21u && cp <= 0x7Eu) {
                has_code_punct = true;
            } else if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x31F0u && cp <= 0x31FFu)) {
                has_kana = true; // Hiragana / Katakana (JP)
            } else if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3000u && cp <= 0x303Fu) || (cp >= 0xFF00u && cp <= 0xFFEFu)) {
                has_cjk = true; // Common CJK unified ideographs + CJK punctuation (JP + CN)
            } else {
                has_other = true;
            }
        }

        double script_mult = 0.25;
        if (!has_other) {
            if (has_ascii_alnum || has_code_punct) script_mult = 2.0;  // EN + code
            else if (has_kana)                     script_mult = 1.8;  // JP Hiragana/Katakana
            else if (has_cjk)                      script_mult = 1.5;  // Common JP+CN CJK
        }
        // Single-byte fallback & special control tokens (<|...|>) stay hot if early in vocab.
        scores[(size_t) id] = script_mult * rank_prior;
    }
    return scores;
}

static bool dequant_head_to_f32(ggml_type src_type, const uint8_t * src_bytes, int64_t n_rows, int64_t K,
                                std::vector<float> & dst_f32) {
    dst_f32.resize((size_t) n_rows * (size_t) K);
    if (src_type == GGML_TYPE_F32) {
        std::memcpy(dst_f32.data(), src_bytes, dst_f32.size() * sizeof(float));
        return true;
    }
    if (src_type == GGML_TYPE_AIF175_U2) {
        if (n_rows % 16 != 0 || K % 512 != 0) return false;
        const size_t sb = (size_t) (K / 512) * AIF175_BLOCK_BYTES;
        for (int64_t s = 0; s < n_rows / 16; ++s) {
            aif175_dequantize_slab(src_bytes + (size_t) s * sb, dst_f32.data() + (size_t) s * 16 * K, K);
        }
        return true;
    }
    if (ai4_v3_is_slab16_decode_type(src_type)) {
        if (n_rows % 16 != 0) return false;
        if (ggml_ai4_slab_nbytes(src_type, K) == 0) return false;
        for (int64_t s = 0; s < n_rows / 16; ++s) {
            if (!ggml_ai4_dequantize_slab(src_type, src_bytes, K, s, dst_f32.data() + (size_t) s * 16 * K)) {
                return false;
            }
        }
        return true;
    }
    const auto * tr = ggml_get_type_traits(src_type);
    if (!tr || !tr->to_float) return false;
    const size_t rsz = ggml_row_size(src_type, K);
    for (int64_t r = 0; r < n_rows; ++r) {
        tr->to_float(src_bytes + (size_t) r * rsz, dst_f32.data() + (size_t) r * K, K);
    }
    return true;
}

static bool encode_tier_buffer(const float * tier_f32, int64_t rows, int64_t K, ggml_type dt, bool cpu_only,
                               std::vector<uint8_t> & out_bytes, double & out_min_cos) {
    out_min_cos = 1.0;
    const size_t nb = amp::amp_exact_tensor_nbytes(dt, K, rows, 1);
    if (nb == 0) return false;
    out_bytes.resize(nb);

    if (dt == GGML_TYPE_AIF175_U2) {
        amp::Aif175Stats st;
        bool ok = false;
#ifdef GGML_USE_CUDA
        ok = cpu_only
            ? amp::aif175_encode_matrix_cpu(tier_f32, rows, K, out_bytes.data(), nb, &st)
            : amp::aif175_encode_matrix(tier_f32, rows, K, out_bytes.data(), nb, &st);
#else
        (void) cpu_only;
        ok = amp::aif175_encode_matrix_cpu(tier_f32, rows, K, out_bytes.data(), nb, &st);
#endif
        out_min_cos = st.min_cos_all;
        return ok && st.nans == 0;
    }

    if (ai4_v3_is_v3_type(dt)) {
        ai4_v3_encode_opts opts;
        opts.use_ldlq   = false;
        opts.hess_scale = false;
        opts.verify_cpu = true;
        bool ok = false;
#ifdef GGML_USE_CUDA
        if (!cpu_only && amp::aif175_cuda_available()) {
            ok = (ai4_v3_cuda_encode_tensor_ex(dt, tier_f32, rows, K, nullptr, nullptr, opts, out_bytes.data(), nb, nullptr) == 0);
        } else
#endif
        {
            ok = ai4_v3_cpu_encode_tensor_ex(dt, tier_f32, rows, K, nullptr, nullptr, opts, out_bytes.data(), nb);
        }
        if (!ok) return false;
        const ai4_v3_verify_stats vs = ai4_v3_verify_dequant_cpu(dt, tier_f32, out_bytes.data(), nb, rows, K, 0.80, false);
        out_min_cos = vs.min_cos;
        return vs.ok && vs.nan_count == 0;
    }

    if (dt == GGML_TYPE_F32) {
        std::memcpy(out_bytes.data(), tier_f32, nb);
        return true;
    }
    if (dt == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(tier_f32, reinterpret_cast<ggml_fp16_t *>(out_bytes.data()), rows * K);
        return true;
    }
    if (dt == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row_ref(tier_f32, reinterpret_cast<ggml_bf16_t *>(out_bytes.data()), rows * K);
        return true;
    }
    ggml_quantize_init(dt);
    const size_t written = ggml_quantize_chunk(dt, tier_f32, out_bytes.data(), 0, rows, K, nullptr);
    return written == nb;
}

static bool fseek64(FILE * fp, uint64_t off, int whence) {
    if (off > (uint64_t) INT64_MAX) return false;
#if defined(_WIN32)
    return _fseeki64(fp, (int64_t) off, whence) == 0;
#else
    return fseeko(fp, (off_t) off, whence) == 0;
#endif
}

static bool same_file_path(const std::string & a, const std::string & b) {
    std::error_code e1, e2, e3;
    const std::filesystem::path pa(a), pb(b);
    if (std::filesystem::exists(pa, e1) && std::filesystem::exists(pb, e2) &&
        !e1 && !e2 && std::filesystem::equivalent(pa, pb, e3) && !e3) {
        return true;
    }
    const auto ca = std::filesystem::weakly_canonical(pa, e1);
    const auto cb = std::filesystem::weakly_canonical(pb, e2);
    return !e1 && !e2 && ca == cb;
}

static bool replace_file_atomic(const std::string & tmp_path, const std::string & dst_path) {
    std::error_code ec;
#if defined(_WIN32)
    std::filesystem::remove(dst_path, ec);
    ec.clear();
#endif
    std::filesystem::rename(tmp_path, dst_path, ec);
    return !ec;
}

static bool write_padded(FILE * fp, const void * data, size_t nbytes, size_t align) {
    if (nbytes > 0 && std::fwrite(data, 1, nbytes, fp) != nbytes) return false;
    const size_t pad = GGML_PAD(nbytes, align) - nbytes;
    if (pad > 0) {
        std::vector<uint8_t> z(pad, 0u);
        if (std::fwrite(z.data(), 1, pad, fp) != pad) return false;
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        print_usage(argv[0]);
        return 2;
    }
    const std::string in_path  = argv[1];
    const std::string out_path = argv[2];
    std::string tiers_spec;
    std::vector<std::string> count_files;
    bool balanced_vocab = false;
    bool dry_run        = false;
    bool cpu_only       = false;

    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tiers" && i + 1 < argc) {
            tiers_spec = argv[++i];
        } else if (arg == "--counts") {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                count_files.emplace_back(argv[++i]);
            }
        } else if (arg == "--balanced-vocab") {
            balanced_vocab = true;
        } else if (arg == "--dry-run") {
            dry_run = true;
        } else if (arg == "--cpu-only") {
            cpu_only = true;
        } else {
            fprintf(stderr, "ERROR: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }
    if (tiers_spec.empty() || (count_files.empty() && !balanced_vocab)) {
        print_usage(argv[0]);
        return 2;
    }
    if (!dry_run && same_file_path(in_path, out_path)) {
        fprintf(stderr, "ERROR: input and output path refer to the same file ('%s')\n", out_path.c_str());
        return 2;
    }

    struct ggml_context * ggml_in = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/true, &ggml_in };
    struct gguf_context * gf_in = gguf_init_from_file(in_path.c_str(), gp);
    if (!gf_in || !ggml_in) {
        fprintf(stderr, "ERROR: failed to open input GGUF '%s'\n", in_path.c_str());
        return 1;
    }

    const int64_t arch_key = gguf_find_key(gf_in, "general.architecture");
    const std::string arch = (arch_key >= 0) ? gguf_get_val_str(gf_in, arch_key) : "";

    const ggml_tensor * head = ggml_get_tensor(ggml_in, "output.weight");
    if (!head || ggml_get_tensor(ggml_in, "output_tier_map") != nullptr) {
        fprintf(stderr, "ERROR: input GGUF must have a single output.weight and no existing output_tier_map\n");
        gguf_free(gf_in);
        ggml_free(ggml_in);
        return 1;
    }

    const int64_t n_embd = head->ne[0];
    const int64_t n_head_rows = head->ne[1];
    int64_t n_vocab = n_head_rows;
    {
        const std::string uk = arch + ".vocab_size_unpadded";
        const int64_t ukey = gguf_find_key(gf_in, uk.c_str());
        if (ukey >= 0) {
            const auto kt = gguf_get_kv_type(gf_in, ukey);
            if (kt == GGUF_TYPE_UINT32) n_vocab = (int64_t) gguf_get_val_u32(gf_in, ukey);
            else if (kt == GGUF_TYPE_INT32) n_vocab = (int64_t) gguf_get_val_i32(gf_in, ukey);
            else if (kt == GGUF_TYPE_UINT64) n_vocab = (int64_t) gguf_get_val_u64(gf_in, ukey);
        }
    }
    if (n_vocab <= 0 || n_vocab > n_head_rows) {
        fprintf(stderr, "ERROR: invalid vocab size %lld vs output.weight rows %lld\n",
                (long long) n_vocab, (long long) n_head_rows);
        gguf_free(gf_in);
        ggml_free(ggml_in);
        return 1;
    }

    std::vector<TierSpec> tiers;
    std::string terr;
    if (!parse_tiers_spec(tiers_spec, n_vocab, head->type, tiers, terr)) {
        fprintf(stderr, "ERROR: %s\n", terr.c_str());
        gguf_free(gf_in);
        ggml_free(ggml_in);
        return 2;
    }

    // Validate shape compatibility for every tier before doing any work.
    size_t total_tier_bytes = 0;
    for (size_t i = 0; i < tiers.size(); ++i) {
        const size_t nb = amp::amp_exact_tensor_nbytes(tiers[i].type, n_embd, tiers[i].rows, 1);
        if (nb == 0) {
            fprintf(stderr, "ERROR: tier %zu (%s, [%lld x %lld]) has incompatible shape (slab types require rows%%16==0 and K%%512 or K%%256)\n",
                    i, ggml_type_name(tiers[i].type), (long long) n_embd, (long long) tiers[i].rows);
            gguf_free(gf_in);
            ggml_free(ggml_in);
            return 2;
        }
        total_tier_bytes += nb;
    }

    const size_t src_bytes = amp::amp_exact_tensor_nbytes(head->type, n_embd, n_vocab, 1);
    const size_t map_bytes = (size_t) n_vocab * sizeof(int32_t);
    int64_t row_off = 0;
    for (size_t i = 0; i < tiers.size(); ++i) {
        const size_t nb = amp::amp_exact_tensor_nbytes(tiers[i].type, n_embd, tiers[i].rows, 1);
        printf("tier %zu: %-11s rows %6lld..%-6lld (%6lld) %6.1f MiB\n",
               i, ggml_type_name(tiers[i].type), (long long) row_off, (long long) (row_off + tiers[i].rows - 1),
               (long long) tiers[i].rows, (double) nb / (1024.0 * 1024.0));
        row_off += tiers[i].rows;
    }
    printf("head: %.1f MiB single %s (real rows) -> %.1f MiB tiered (%.3f bpw), map %.2f MiB, total %.1f MiB\n",
           (double) src_bytes / (1024.0 * 1024.0), ggml_type_name(head->type),
           (double) total_tier_bytes / (1024.0 * 1024.0),
           (double) total_tier_bytes * 8.0 / ((double) n_vocab * (double) n_embd),
           (double) map_bytes / (1024.0 * 1024.0),
           (double) (total_tier_bytes + map_bytes) / (1024.0 * 1024.0));

    if (dry_run) {
        gguf_free(gf_in);
        ggml_free(ggml_in);
        return 0;
    }

    // Build frequency ordering (most frequent / highest priority first; ties by token id).
    std::vector<int64_t> counts((size_t) n_vocab, 0);
    int64_t total_seen = 0;
    if (!count_files.empty()) {
        if (!load_token_counts(count_files, n_vocab, counts, total_seen)) {
            gguf_free(gf_in);
            ggml_free(ggml_in);
            return 1;
        }
        int64_t n_seen_ids = 0;
        for (int64_t c : counts) n_seen_ids += (c > 0);
        printf("counts: %lld tokens from %zu file(s), %lld of %lld token ids seen\n",
               (long long) total_seen, count_files.size(), (long long) n_seen_ids, (long long) n_vocab);
    }

    std::vector<double> bal_scores;
    if (balanced_vocab) {
        bal_scores = build_balanced_vocab_scores(gf_in, n_vocab);
        printf("balanced-vocab: computed EN+code+common JP+CN priority across %lld tokens\n", (long long) n_vocab);
    }

    std::vector<int32_t> order((size_t) n_vocab);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (counts[(size_t) a] != counts[(size_t) b]) return counts[(size_t) a] > counts[(size_t) b];
        if (!bal_scores.empty() && bal_scores[(size_t) a] != bal_scores[(size_t) b]) {
            return bal_scores[(size_t) a] > bal_scores[(size_t) b];
        }
        return a < b;
    });

    std::vector<int32_t> tmap((size_t) n_vocab, 0);
    for (int64_t pos = 0; pos < n_vocab; ++pos) {
        tmap[(size_t) order[(size_t) pos]] = (int32_t) pos;
    }

    // Read input file and decode output.weight (only needed if any tier requantizes or source is slab).
    FILE * fin = std::fopen(in_path.c_str(), "rb");
    if (!fin) {
        fprintf(stderr, "ERROR: cannot open '%s' for reading\n", in_path.c_str());
        gguf_free(gf_in);
        ggml_free(ggml_in);
        return 1;
    }
    const size_t data_off = gguf_get_data_offset(gf_in);
    const int64_t head_tid = gguf_find_tensor(gf_in, "output.weight");
    const size_t  head_off = data_off + gguf_get_tensor_offset(gf_in, head_tid);
    const size_t  head_nb  = gguf_get_tensor_size(gf_in, head_tid);

    std::vector<uint8_t> head_raw(head_nb);
    if (!fseek64(fin, (uint64_t) head_off, SEEK_SET) || std::fread(head_raw.data(), 1, head_nb, fin) != head_nb) {
        fprintf(stderr, "ERROR: failed to read output.weight payload\n");
        std::fclose(fin);
        gguf_free(gf_in);
        ggml_free(ggml_in);
        return 1;
    }

    const bool src_is_slab = is_slab_tier_type(head->type) || ai4_v3_is_slab16_decode_type(head->type);
    bool need_f32 = src_is_slab;
    for (const auto & ts : tiers) {
        if (ts.type != head->type) need_f32 = true;
    }
    std::vector<float> head_f32;
    if (need_f32) {
        if (!dequant_head_to_f32(head->type, head_raw.data(), n_head_rows, n_embd, head_f32)) {
            fprintf(stderr, "ERROR: failed to dequantize output.weight (%s)\n", ggml_type_name(head->type));
            std::fclose(fin);
            gguf_free(gf_in);
            ggml_free(ggml_in);
            return 1;
        }
    }

    // Encode each tier.
    std::vector<std::vector<uint8_t>> tier_payloads(tiers.size());
    int64_t at = 0;
    bool used_aif175 = false;
    bool used_ait    = false;
    std::vector<int> ait_types;
    for (size_t i = 0; i < tiers.size(); ++i) {
        const auto & ts = tiers[i];
        if (ts.type == GGML_TYPE_AIF175_U2) used_aif175 = true;
        if (ai4_v3_is_aitk_type(ts.type)) {
            used_ait = true;
            if (std::find(ait_types.begin(), ait_types.end(), (int) ts.type) == ait_types.end()) {
                ait_types.push_back((int) ts.type);
            }
        }
        if (ts.type == head->type && !src_is_slab) {
            const size_t rsz = ggml_row_size(head->type, n_embd);
            tier_payloads[i].resize((size_t) ts.rows * rsz);
            for (int64_t r = 0; r < ts.rows; ++r) {
                const int32_t tok = order[(size_t) (at + r)];
                std::memcpy(tier_payloads[i].data() + (size_t) r * rsz,
                            head_raw.data() + (size_t) tok * rsz, rsz);
            }
            printf("  encoded output_tier%zu (%s, copied byte-for-byte, %lld rows)\n",
                   i, ggml_type_name(ts.type), (long long) ts.rows);
        } else {
            std::vector<float> sub((size_t) ts.rows * (size_t) n_embd);
            for (int64_t r = 0; r < ts.rows; ++r) {
                const int32_t tok = order[(size_t) (at + r)];
                std::memcpy(sub.data() + (size_t) r * (size_t) n_embd,
                            head_f32.data() + (size_t) tok * (size_t) n_embd,
                            (size_t) n_embd * sizeof(float));
            }
            double min_cos = 1.0;
            if (!encode_tier_buffer(sub.data(), ts.rows, n_embd, ts.type, cpu_only, tier_payloads[i], min_cos)) {
                fprintf(stderr, "ERROR: failed to encode output_tier%zu (%s)\n", i, ggml_type_name(ts.type));
                std::fclose(fin);
                gguf_free(gf_in);
                ggml_free(ggml_in);
                return 1;
            }
            printf("  encoded output_tier%zu (%s, %lld rows, %.1f MiB, min_cos=%.4f)\n",
                   i, ggml_type_name(ts.type), (long long) ts.rows,
                   (double) tier_payloads[i].size() / (1024.0 * 1024.0), min_cos);
        }
        at += ts.rows;
    }
    head_f32.clear();
    head_f32.shrink_to_fit();
    head_raw.clear();
    head_raw.shrink_to_fit();

    // Build output GGUF header (all original tensors except output.weight, followed by output_tier0..N + output_tier_map).
    struct gguf_context * gf_out = gguf_init_empty();
    gguf_set_kv(gf_out, gf_in);
    const size_t align_out = gguf_get_alignment(gf_out);
    if (used_aif175) {
        gguf_set_val_str(gf_out, "ait.fractional.175.contract", AIF175_CONTRACT);
    }
    if (used_ait) {
        gguf_set_val_u32(gf_out, "ait.format_version", 2u);
        for (int tt : ait_types) {
            const uint32_t mul = ai4_v3_aitk_mul((ggml_type) tt);
            if (mul != 0u) {
                const std::string k = "ait.multiplier." + std::to_string(tt);
                gguf_set_val_u32(gf_out, k.c_str(), mul);
            }
        }
    }

    struct ggml_init_params mp = { 1024u * 1024u, nullptr, true };
    struct ggml_context * ggml_new = ggml_init(mp);

    const int64_t n_in_tensors = gguf_get_n_tensors(gf_in);
    std::vector<int64_t> keep_tids;
    keep_tids.reserve((size_t) n_in_tensors);
    for (int64_t tid = 0; tid < n_in_tensors; ++tid) {
        const char * name = gguf_get_tensor_name(gf_in, tid);
        if (std::strcmp(name, "output.weight") == 0) continue;
        ggml_tensor * t = ggml_get_tensor(ggml_in, name);
        gguf_add_tensor(gf_out, t);
        keep_tids.push_back(tid);
    }
    for (size_t i = 0; i < tiers.size(); ++i) {
        ggml_tensor * tt = ggml_new_tensor_2d(ggml_new, tiers[i].type, n_embd, tiers[i].rows);
        const std::string tname = "output_tier" + std::to_string(i);
        ggml_set_name(tt, tname.c_str());
        gguf_add_tensor(gf_out, tt);
    }
    {
        ggml_tensor * mt = ggml_new_tensor_1d(ggml_new, GGML_TYPE_I32, n_vocab);
        ggml_set_name(mt, "output_tier_map");
        gguf_add_tensor(gf_out, mt);
    }

    const std::string tmp_out_path = out_path + "." +
        std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp";
    if (!gguf_write_to_file(gf_out, tmp_out_path.c_str(), /*only_meta=*/true)) {
        fprintf(stderr, "ERROR: failed to write GGUF metadata to '%s'\n", tmp_out_path.c_str());
        std::error_code ec;
        std::filesystem::remove(tmp_out_path, ec);
        std::fclose(fin);
        gguf_free(gf_out);
        ggml_free(ggml_new);
        gguf_free(gf_in);
        ggml_free(ggml_in);
        return 1;
    }

    FILE * fout = std::fopen(tmp_out_path.c_str(), "ab");
    if (!fout) {
        fprintf(stderr, "ERROR: failed to open '%s' for payload append\n", tmp_out_path.c_str());
        std::error_code ec;
        std::filesystem::remove(tmp_out_path, ec);
        std::fclose(fin);
        gguf_free(gf_out);
        ggml_free(ggml_new);
        gguf_free(gf_in);
        ggml_free(ggml_in);
        return 1;
    }

    std::vector<uint8_t> copy_buf(16u * 1024u * 1024u);
    bool write_ok = true;
    for (int64_t tid : keep_tids) {
        const size_t off = data_off + gguf_get_tensor_offset(gf_in, tid);
        const size_t nb  = gguf_get_tensor_size(gf_in, tid);
        if (!fseek64(fin, (uint64_t) off, SEEK_SET)) { write_ok = false; break; }
        size_t rem = nb;
        while (rem > 0) {
            const size_t chunk = std::min(rem, copy_buf.size());
            if (std::fread(copy_buf.data(), 1, chunk, fin) != chunk ||
                std::fwrite(copy_buf.data(), 1, chunk, fout) != chunk) {
                write_ok = false;
                break;
            }
            rem -= chunk;
        }
        if (!write_ok) break;
        const size_t pad = GGML_PAD(nb, align_out) - nb;
        if (pad > 0) {
            std::vector<uint8_t> z(pad, 0u);
            if (std::fwrite(z.data(), 1, pad, fout) != pad) { write_ok = false; break; }
        }
    }
    for (size_t i = 0; write_ok && i < tiers.size(); ++i) {
        write_ok = write_padded(fout, tier_payloads[i].data(), tier_payloads[i].size(), align_out);
    }
    if (write_ok) {
        write_ok = write_padded(fout, tmap.data(), map_bytes, align_out);
    }

    if (std::fflush(fout) != 0) write_ok = false;
    if (std::fclose(fout) != 0) write_ok = false;
    std::fclose(fin);
    gguf_free(gf_out);
    ggml_free(ggml_new);
    gguf_free(gf_in);
    ggml_free(ggml_in);

    if (!write_ok) {
        std::error_code ec;
        std::filesystem::remove(tmp_out_path, ec);
        fprintf(stderr, "ERROR: I/O error writing '%s'\n", out_path.c_str());
        return 1;
    }
    if (!replace_file_atomic(tmp_out_path, out_path)) {
        std::error_code ec;
        std::filesystem::remove(tmp_out_path, ec);
        fprintf(stderr, "ERROR: failed finalizing '%s'\n", out_path.c_str());
        return 1;
    }
    printf("wrote %s\n", out_path.c_str());
    return 0;
}
