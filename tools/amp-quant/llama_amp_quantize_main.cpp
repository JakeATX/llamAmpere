#include "ai4_v3_encode.h"
#include "amp_cal_engine.h"
#include "amp_cal_format.h"
#include "amp_default_calib.h"
#include "amp_fold.h"
#include "amp_mckp_alloc.h"
#include "amp_portability.h"

#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

static void print_usage(const char * prog) {
    printf("Usage:\n"
           "  %s -m <model-bf16.gguf> -o <model-out.gguf> [options]\n\n"
           "One-command native C++/CUDA AmpInt+ quantizer for any GGUF architecture supported by llama.cpp.\n"
           "Zero Python, zero PyTorch, automatic safety guardrails, resumable checkpoints, and live verification.\n\n"
           "Targeting options:\n"
           "  -m, --model <path>         Input BF16/F16/F32 GGUF model (required)\n"
           "  -o, --out <path>           Output quantized GGUF path (required unless --dry-run)\n"
           "  --bpw <float>              Target bits per weight across trunk+head (default: 4.0)\n"
           "  --target-vram <size>       Auto-fit budget for GPU VRAM (e.g. 24g, 12g, 10g, 8g, or MiB)\n"
           "  --ctx <tokens>             Context window reserved with --target-vram (e.g. 256k, 250k; default: 256k)\n"
           "  --headed / --headless      Small-card display headroom (-1024 MiB vs -500 MiB; default: --headed)\n"
           "\nCalibration options:\n"
           "  --cal <file.ampcal>        Reuse precomputed .ampcal calibration file (skips auto-calibration)\n"
           "  -f, --calib-file <txt>     Custom calibration text file for auto-calibration (default: built-in corpus)\n"
           "  --cal-tokens <N>           Tokens for auto-calibration (default: 32768)\n"
           "  --cal-probe / --no-probe   Run sensitivity probing during auto-calibration (default: ON)\n"
           "  --compact-cal              Use compact diagonal calibration if auto-calibrating\n"
           "  --max-acc-ram <GiB>        Max host RAM budget for calibration accumulators (default: auto)\n"
           "  --allow-unweighted         Permit encoding without a calibration file (--no-cal)\n"
           "  --no-cal                   Skip calibration entirely (requires --allow-unweighted)\n"
           "\nEncoder & safety options:\n"
           "  --quality <fast|standard>  fast: 1-pass Viterbi; standard: 2-pass + MM polish (default: standard)\n"
           "  --no-fold                  Disable on-the-fly algebraic norm/SwiGLU folding\n"
           "  --embd-fmt <q8_0|keep>     Token embedding format (default: q8_0; slab16 forbidden)\n"
           "  --work-dir <dir>           Resumable checkpoint directory (default: <out>.work)\n"
           "  --no-resume                Ignore existing checkpoint shards in work-dir\n"
           "  --keep-work                Keep checkpoint directory after successful completion\n"
           "  --verify / --no-verify     100%% slab verification + 64-token live smoke check (default: ON)\n"
           "  --smoke-tokens <N>         Tokens for live post-encode smoke check (0 disables; default: 64)\n"
           "  --dry-run                  Print discovered plan, exact size, and bit breakdown, then exit\n"
           "  -ngl, --gpu-layers <N>     GPU layers during calibration/smoke check (-1 = auto)\n"
           "  -t, --threads <N>          CPU threads (default: auto)\n"
           "  --cpu-only                 Pure CPU encoding & calibration (zero CUDA init)\n"
           "  -v, --verbose              Verbose per-tensor logging\n"
           "  -h, --help                 Show this help\n",
           prog);
}

static uint64_t parse_vram_mib(const std::string & s) {
    if (s.empty()) return 0;
    std::string l = s;
    for (char & c : l) c = (char) std::tolower((unsigned char) c);
    char * end = nullptr;
    const double val = std::strtod(l.c_str(), &end);
    if (val <= 0.0 || !end) return 0;
    const std::string unit(end);
    if (unit == "g" || unit == "gb" || unit == "gib") return (uint64_t) std::llround(val * 1024.0);
    if (unit == "m" || unit == "mb" || unit == "mib" || unit.empty()) return (uint64_t) std::llround(val);
    return 0;
}

static uint32_t parse_ctx_tokens(const std::string & s) {
    if (s.empty()) return 262144u;
    std::string l = s;
    for (char & c : l) c = (char) std::tolower((unsigned char) c);
    char * end = nullptr;
    const double val = std::strtod(l.c_str(), &end);
    if (val <= 0.0 || !end) return 262144u;
    const std::string unit(end);
    if (unit == "k") return (uint32_t) std::llround(val * 1024.0);
    if (unit == "m") return (uint32_t) std::llround(val * 1024.0 * 1024.0);
    return (uint32_t) std::llround(val);
}

static int64_t read_gguf_kv_i64(struct gguf_context * gf, const char * key, int64_t def) {
    const int64_t kid = gguf_find_key(gf, key);
    if (kid < 0) return def;
    switch (gguf_get_kv_type(gf, kid)) {
        case GGUF_TYPE_UINT16: return (int64_t) gguf_get_val_u16(gf, kid);
        case GGUF_TYPE_INT16:  return (int64_t) gguf_get_val_i16(gf, kid);
        case GGUF_TYPE_UINT32: return (int64_t) gguf_get_val_u32(gf, kid);
        case GGUF_TYPE_INT32:  return (int64_t) gguf_get_val_i32(gf, kid);
        case GGUF_TYPE_UINT64: return (int64_t) gguf_get_val_u64(gf, kid);
        case GGUF_TYPE_INT64:  return (int64_t) gguf_get_val_i64(gf, kid);
        default:               return def;
    }
}

static double min_cos_floor_for_type(ggml_type t, bool has_hess) {
    if (has_hess) {
        switch (t) {
            case GGML_TYPE_Q8_0:         return 0.9980;
            case GGML_TYPE_AI65NL:       return 0.9950;
            case GGML_TYPE_Q6_K:         return 0.9940;
            case GGML_TYPE_AIT5_U:       return 0.9850;
            case GGML_TYPE_AIT4_U:
            case GGML_TYPE_AIT4_U2:
            case GGML_TYPE_AIT4_U2_512:  return 0.9600;
            case GGML_TYPE_AIT3_U:
            case GGML_TYPE_AIT3_U2:
            case GGML_TYPE_AIT3_U2_512:  return 0.9200;
            case GGML_TYPE_AIF25_V3:
            case GGML_TYPE_AIF25_V3_128: return 0.9000;
            case GGML_TYPE_AIT2_U:
            case GGML_TYPE_AIT2_U2:
            case GGML_TYPE_AIT2_U2_512:  return 0.8700;
            default:                     return 0.9000;
        }
    }
    switch (t) {
        case GGML_TYPE_Q8_0:         return 0.9990;
        case GGML_TYPE_AI65NL:       return 0.9980;
        case GGML_TYPE_AIT5_U:       return 0.9920;
        case GGML_TYPE_AIT4_U:
        case GGML_TYPE_AIT4_U2:
        case GGML_TYPE_AIT4_U2_512:  return 0.9850;
        case GGML_TYPE_AIT3_U:
        case GGML_TYPE_AIT3_U2:
        case GGML_TYPE_AIT3_U2_512:  return 0.9650;
        case GGML_TYPE_AIF25_V3:
        case GGML_TYPE_AIF25_V3_128: return 0.9500;
        default:                     return 0.9200;
    }
}

static bool convert_raw_slice_to_f32(ggml_type src_type, const uint8_t * src, int64_t M, int64_t K, std::vector<float> & out) {
    out.resize((size_t) M * (size_t) K);
    const size_t row_bytes = ggml_row_size(src_type, K);
    if (src_type == GGML_TYPE_F32) {
        std::memcpy(out.data(), src, (size_t) M * (size_t) K * sizeof(float));
        return true;
    }
    if (src_type == GGML_TYPE_F16) {
        for (int64_t r = 0; r < M; ++r) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src + (size_t) r * row_bytes),
                                   out.data() + (size_t) r * (size_t) K, K);
        }
        return true;
    }
    if (src_type == GGML_TYPE_BF16) {
        for (int64_t r = 0; r < M; ++r) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src + (size_t) r * row_bytes),
                                   out.data() + (size_t) r * (size_t) K, K);
        }
        return true;
    }
    const auto * tr = ggml_get_type_traits(src_type);
    if (!tr || !tr->to_float) return false;
    for (int64_t r = 0; r < M; ++r) {
        tr->to_float(src + (size_t) r * row_bytes, out.data() + (size_t) r * (size_t) K, K);
    }
    return true;
}

static bool encode_f32_to_raw_type(const float * src, int64_t n_rows, int64_t K, ggml_type dst_type, const float * imat_w, std::vector<uint8_t> & out) {
    if (dst_type == GGML_TYPE_F32) {
        out.resize((size_t) n_rows * (size_t) K * sizeof(float));
        std::memcpy(out.data(), src, out.size());
        return true;
    }
    if (dst_type == GGML_TYPE_F16) {
        out.resize((size_t) n_rows * (size_t) K * sizeof(ggml_fp16_t));
        ggml_fp32_to_fp16_row(src, reinterpret_cast<ggml_fp16_t *>(out.data()), n_rows * K);
        return true;
    }
    if (dst_type == GGML_TYPE_BF16) {
        out.resize((size_t) n_rows * (size_t) K * sizeof(ggml_bf16_t));
        ggml_fp32_to_bf16_row_ref(src, reinterpret_cast<ggml_bf16_t *>(out.data()), n_rows * K);
        return true;
    }
    const int64_t blck = ggml_blck_size(dst_type);
    if (blck <= 0 || (K % blck) != 0) return false;
    const size_t row_sz = ggml_row_size(dst_type, K);
    out.resize((size_t) n_rows * row_sz);
    ggml_quantize_init(dst_type);
    const float * eff_imat = (dst_type == GGML_TYPE_Q8_0) ? nullptr : imat_w;
    const size_t got = ggml_quantize_chunk(dst_type, src, out.data(), 0, n_rows, K, eff_imat);
    return got == out.size();
}

static bool write_padding_zeros(std::ofstream & fout, size_t nbytes) {
    static const char zeros[4096] = {};
    while (nbytes > 0) {
        const size_t chunk = std::min(nbytes, sizeof(zeros));
        fout.write(zeros, (std::streamsize) chunk);
        if (!fout.good()) return false;
        nbytes -= chunk;
    }
    return true;
}

// Resumable checkpoint shard header (64 bytes, integrity-checked with SHA-256).
struct ShardHeader {
    char     magic[8]; // "AMPSHD01"
    int32_t  dst_type;
    uint32_t reserved;
    int64_t  K;
    int64_t  M;
    int64_t  E;
    uint64_t payload_bytes;
    uint8_t  payload_sha256[32];
};

static bool try_load_shard(
        const fs::path & shard_path,
        ggml_type expected_type,
        int64_t K, int64_t M, int64_t E,
        size_t expected_bytes,
        std::vector<uint8_t> & out_payload) {
    std::ifstream ifs(shard_path, std::ios::binary);
    if (!ifs) return false;
    ShardHeader hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (ifs.gcount() != (std::streamsize) sizeof(hdr)) return false;
    if (std::memcmp(hdr.magic, "AMPSHD01", 8) != 0) return false;
    if (hdr.dst_type != (int32_t) expected_type || hdr.K != K || hdr.M != M || hdr.E != E ||
        hdr.payload_bytes != (uint64_t) expected_bytes) {
        return false;
    }
    out_payload.resize(expected_bytes);
    ifs.read(reinterpret_cast<char *>(out_payload.data()), (std::streamsize) expected_bytes);
    if ((size_t) ifs.gcount() != expected_bytes) return false;

    amp::Sha256 sha;
    sha.update(out_payload.data(), out_payload.size());
    const auto got = sha.finish();
    return std::memcmp(got.data(), hdr.payload_sha256, 32) == 0;
}

static bool save_shard_atomic(
        const fs::path & shard_path,
        ggml_type dst_type,
        int64_t K, int64_t M, int64_t E,
        const std::vector<uint8_t> & payload) {
    ShardHeader hdr{};
    std::memcpy(hdr.magic, "AMPSHD01", 8);
    hdr.dst_type      = (int32_t) dst_type;
    hdr.K             = K;
    hdr.M             = M;
    hdr.E             = E;
    hdr.payload_bytes = (uint64_t) payload.size();
    amp::Sha256 sha;
    sha.update(payload.data(), payload.size());
    const auto dig = sha.finish();
    std::memcpy(hdr.payload_sha256, dig.data(), 32);

    const fs::path tmp = amp::make_unique_tmp_path(shard_path);
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(payload.data()), (std::streamsize) payload.size());
    ofs.flush();
    const bool ok = ofs.good();
    ofs.close();
    if (!ok) {
        std::error_code ec;
        fs::remove(tmp, ec);
        return false;
    }
    return amp::atomic_replace_file(tmp, shard_path);
}

// Live 64-token forward-pass smoke verification loading the newly written GGUF through llama.cpp itself.
static bool run_live_smoke_check(
        const std::string & quant_gguf_path,
        int32_t smoke_tokens,
        int32_t ngl,
        int32_t n_threads,
        bool cpu_only,
        std::string & err_out) {
    if (smoke_tokens <= 0) return true;
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cpu_only ? 0 : (ngl >= 0 ? ngl : 999);

    llama_model * model = llama_model_load_from_file(quant_gguf_path.c_str(), mparams);
    if (!model) {
        err_out = "smoke check failed: llama_model_load_from_file rejected quantized GGUF";
        return false;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string text = amp::build_default_calibration_corpus(4096);
    std::vector<llama_token> toks = common_tokenize(vocab, text, false, false);
    const int32_t n_eval = std::min<int32_t>(smoke_tokens, (int32_t) toks.size());
    if (n_eval < 4) {
        llama_model_free(model);
        err_out = "smoke check failed: tokenizer returned < 4 tokens";
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) std::max<int32_t>(64, n_eval);
    cparams.n_batch         = cparams.n_ctx;
    cparams.n_ubatch        = cparams.n_ctx;
    cparams.n_threads       = (n_threads > 0) ? n_threads : 4;
    cparams.n_threads_batch = cparams.n_threads;

    llama_context * lctx = llama_init_from_model(model, cparams);
    if (!lctx) {
        llama_model_free(model);
        err_out = "smoke check failed: llama_init_from_model failed";
        return false;
    }

    common_batch batch(lctx);
    const llama_token bos = llama_vocab_bos(vocab);
    const bool use_bos    = (bos >= 0 && llama_vocab_get_add_bos(vocab));
    for (int32_t k = 0; k < n_eval; ++k) {
        batch.add((k == 0 && use_bos) ? bos : toks[(size_t) k], k, 0, true);
    }
    const int rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0) {
        llama_free(lctx);
        llama_model_free(model);
        err_out = "smoke check failed: forward pass returned rc=" + std::to_string(rc);
        return false;
    }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    double nll_sum = 0.0;
    int n_scored = 0;
    for (int32_t k = 0; k + 1 < n_eval; ++k) {
        const float * logits = llama_get_logits_ith(lctx, k);
        if (!logits) {
            llama_free(lctx);
            llama_model_free(model);
            err_out = "smoke check failed: null logits at pos " + std::to_string(k);
            return false;
        }
        float max_l = -1e30f;
        for (int v = 0; v < n_vocab; ++v) {
            if (!std::isfinite(logits[v])) {
                llama_free(lctx);
                llama_model_free(model);
                err_out = "smoke check failed: non-finite logit detected at pos " + std::to_string(k);
                return false;
            }
            if (logits[v] > max_l) max_l = logits[v];
        }
        double sum_e = 0.0;
        for (int v = 0; v < n_vocab; ++v) sum_e += std::exp((double) (logits[v] - max_l));
        const double lse = (double) max_l + std::log(std::max(sum_e, 1e-30));
        const llama_token next_tok = toks[(size_t) (k + 1)];
        if (next_tok >= 0 && next_tok < n_vocab) {
            nll_sum += lse - (double) logits[next_tok];
            ++n_scored;
        }
    }

    llama_free(lctx);
    llama_model_free(model);

    const double mean_nll = (n_scored > 0) ? (nll_sum / (double) n_scored) : 100.0;
    const double ppl = std::exp(std::min(mean_nll, 50.0));
    if (!std::isfinite(ppl) || ppl > 1e6) {
        err_out = "smoke check failed: degenerate perplexity (" + std::to_string(ppl) + ")";
        return false;
    }
    printf("[llama-amp-quantize] Live smoke check PASS (%d tokens, 0 NaNs, sanity PPL=%.2f)\n", n_eval, ppl);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    const auto t_start = std::chrono::steady_clock::now();

    std::string model_path, out_path, cal_path, calib_file, work_dir;
    std::string quality_str = "standard";
    std::string embd_fmt    = "q8_0";
    double      target_bpw  = 4.0;
    uint64_t    vram_mib    = 0;
    uint32_t    target_ctx  = 262144u;
    bool        headed      = true;
    int64_t     cal_tokens  = 32768;
    bool        cal_probe   = true;
    bool        compact_cal = false;
    double      max_acc_ram = 0.0;
    bool        no_cal      = false;
    bool        allow_unwt  = false;
    bool        enable_fold = true;
    bool        do_resume   = true;
    bool        keep_work   = false;
    bool        verify      = true;
    int32_t     smoke_toks  = 64;
    bool        dry_run     = false;
    int32_t     ngl         = -1;
    int32_t     n_threads   = 0;
    bool        cpu_only    = false;
    bool        verbose     = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if ((a == "-m" || a == "--model") && i + 1 < argc)     model_path  = argv[++i];
        else if ((a == "-o" || a == "--out") && i + 1 < argc)       out_path    = argv[++i];
        else if (a == "--bpw" && i + 1 < argc)                      target_bpw  = std::atof(argv[++i]);
        else if (a == "--target-vram" && i + 1 < argc)              vram_mib    = parse_vram_mib(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc)                      target_ctx  = parse_ctx_tokens(argv[++i]);
        else if (a == "--headed")                                   headed      = true;
        else if (a == "--headless")                                 headed      = false;
        else if (a == "--cal" && i + 1 < argc)                      cal_path    = argv[++i];
        else if ((a == "-f" || a == "--calib-file") && i + 1 < argc) calib_file = argv[++i];
        else if (a == "--cal-tokens" && i + 1 < argc)               cal_tokens  = std::atoll(argv[++i]);
        else if (a == "--cal-probe")                                cal_probe   = true;
        else if (a == "--no-probe")                                 cal_probe   = false;
        else if (a == "--compact-cal")                              compact_cal = true;
        else if (a == "--max-acc-ram" && i + 1 < argc)              max_acc_ram = std::atof(argv[++i]);
        else if (a == "--no-cal")                                   no_cal      = true;
        else if (a == "--allow-unweighted")                         allow_unwt  = true;
        else if (a == "--quality" && i + 1 < argc)                  quality_str = argv[++i];
        else if (a == "--no-fold")                                  enable_fold = false;
        else if (a == "--embd-fmt" && i + 1 < argc)                 embd_fmt    = argv[++i];
        else if (a == "--work-dir" && i + 1 < argc)                 work_dir    = argv[++i];
        else if (a == "--no-resume")                                do_resume   = false;
        else if (a == "--keep-work")                                keep_work   = true;
        else if (a == "--verify")                                   verify      = true;
        else if (a == "--no-verify")                                verify      = false;
        else if (a == "--smoke-tokens" && i + 1 < argc)             smoke_toks  = std::atoi(argv[++i]);
        else if (a == "--dry-run")                                  dry_run     = true;
        else if ((a == "-ngl" || a == "--gpu-layers") && i + 1 < argc) ngl      = std::atoi(argv[++i]);
        else if ((a == "-t" || a == "--threads") && i + 1 < argc)   n_threads   = std::atoi(argv[++i]);
        else if (a == "--cpu-only")                                 cpu_only    = true;
        else if (a == "-v" || a == "--verbose")                     verbose     = true;
        else {
            fprintf(stderr, "ERROR: unknown argument '%s'\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty() || (!dry_run && out_path.empty())) {
        fprintf(stderr, "ERROR: -m/--model and -o/--out (or --dry-run) are required\n");
        print_usage(argv[0]);
        return 1;
    }
    if (no_cal && !allow_unwt) {
        fprintf(stderr, "ERROR: --no-cal skips Hessian calibration and degrades quality severely; pass --allow-unweighted to confirm\n");
        return 2;
    }
    if (quality_str != "fast" && quality_str != "standard") {
        fprintf(stderr, "ERROR: --quality must be 'fast' or 'standard' (got '%s')\n", quality_str.c_str());
        return 2;
    }

    // 1. Fingerprint input GGUF and open GGUF header metadata.
    std::array<uint8_t, 32> model_sha{};
    uint64_t model_file_size = 0;
    if (!amp::fingerprint_gguf_header(model_path, model_sha, model_file_size)) {
        fprintf(stderr, "ERROR: cannot read/fingerprint input GGUF '%s'\n", model_path.c_str());
        return 2;
    }
    const std::string fp_hex = amp::Sha256::to_hex(model_sha).substr(0, 16);

    struct ggml_context * ggml_in = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&ggml_in };
    struct gguf_context * gf_in = gguf_init_from_file(model_path.c_str(), gp);
    if (!gf_in || !ggml_in) {
        fprintf(stderr, "ERROR: failed to open input GGUF '%s'\n", model_path.c_str());
        if (gf_in) gguf_free(gf_in);
        if (ggml_in) ggml_free(ggml_in);
        return 2;
    }
    auto cleanup_in = [&]() {
        gguf_free(gf_in);
        ggml_free(ggml_in);
    };

    const int64_t n_in = gguf_get_n_tensors(gf_in);
    const int64_t split_count = read_gguf_kv_i64(gf_in, "split.count", 1);
    const int64_t split_tensors = read_gguf_kv_i64(gf_in, "split.tensors.count", n_in);
    if (split_count > 1 || split_tensors > n_in) {
        fprintf(stderr, "ERROR: multi-shard split GGUF detected (split.count=%lld); merge first with: llama-gguf-split --merge %s merged.gguf\n",
                (long long) split_count, model_path.c_str());
        cleanup_in();
        return 2;
    }

    std::string arch = "unknown";
    {
        const int64_t kid = gguf_find_key(gf_in, "general.architecture");
        if (kid >= 0 && gguf_get_kv_type(gf_in, kid) == GGUF_TYPE_STRING) {
            arch = gguf_get_val_str(gf_in, kid);
        }
    }
    const uint32_t n_layers = (uint32_t) std::max<int64_t>(0, read_gguf_kv_i64(gf_in, (arch + ".block_count").c_str(), 0));
    const uint32_t n_head_kv = (uint32_t) std::max<int64_t>(0, read_gguf_kv_i64(gf_in, (arch + ".attention.head_count_kv").c_str(), 4));
    const uint32_t head_dim = (uint32_t) std::max<int64_t>(64, read_gguf_kv_i64(gf_in, (arch + ".attention.key_length").c_str(), 128));

    // Setup checkpoint work directory + exclusive file lock (unless --dry-run).
    if (work_dir.empty() && !out_path.empty()) {
        work_dir = out_path + ".work";
    }
    amp::FileLock work_lock;
    fs::path shard_dir;
    if (!dry_run) {
        shard_dir = fs::path(work_dir) / fp_hex;
        std::error_code ec;
        fs::create_directories(shard_dir, ec);
        if (!work_lock.try_lock(fs::path(work_dir) / "amp_quant.lock")) {
            fprintf(stderr, "ERROR: another llama-amp-quantize process holds lock on '%s'\n", work_dir.c_str());
            cleanup_in();
            return 2;
        }
    }

    // 2. Load or Auto-Run Calibration (.ampcal)
    amp::AmpCalReader cal_reader;
    bool have_cal = false;
    if (!no_cal) {
        std::string eff_cal_path = cal_path;
        if (eff_cal_path.empty() && !dry_run) {
            eff_cal_path = (shard_dir / "auto.ampcal").string();
            // Check if a valid matching auto.ampcal already exists for resume!
            std::string rerr;
            if (do_resume && fs::exists(eff_cal_path) && cal_reader.open(eff_cal_path, &rerr) &&
                cal_reader.meta().model_sha256 == model_sha && cal_reader.meta().model_file_size == model_file_size) {
                printf("[llama-amp-quantize] Reusing existing calibration '%s' (%llu tokens, %zu probes)\n",
                       eff_cal_path.c_str(), (unsigned long long) cal_reader.meta().n_tokens_cal,
                       cal_reader.meta().probes.size());
                have_cal = true;
            } else {
                printf("[llama-amp-quantize] No --cal supplied; running automatic calibration into '%s'...\n", eff_cal_path.c_str());
                amp::AmpCalOptions copts;
                copts.model_path      = model_path;
                copts.out_path        = eff_cal_path;
                copts.calib_text_path = calib_file;
                copts.n_tokens        = cal_tokens;
                copts.n_gpu_layers    = ngl;
                copts.n_threads       = n_threads;
                copts.cpu_only        = cpu_only;
                copts.compact_cal     = compact_cal;
                copts.max_acc_ram_gib = max_acc_ram;
                copts.run_probe       = cal_probe;
                copts.verbose         = verbose;

                const amp::AmpCalSummary csum = amp::amp_run_calibration(copts);
                if (!csum.ok) {
                    fprintf(stderr, "ERROR: auto-calibration failed: %s\n", csum.error_msg.c_str());
                    cleanup_in();
                    return 2;
                }
            }
        }
        if (!have_cal && !eff_cal_path.empty()) {
            std::string rerr;
            if (!cal_reader.open(eff_cal_path, &rerr)) {
                fprintf(stderr, "ERROR: failed opening calibration '%s': %s\n", eff_cal_path.c_str(), rerr.c_str());
                cleanup_in();
                return 2;
            }
            if (cal_reader.meta().model_sha256 != model_sha || cal_reader.meta().model_file_size != model_file_size) {
                fprintf(stderr, "ERROR: calibration file '%s' was built for a different GGUF model (fingerprint mismatch)\n",
                        eff_cal_path.c_str());
                cleanup_in();
                return 2;
            }
            have_cal = true;
        }
    }

    // 3. Build tensor inventory & run C++ MCKP mixed-precision allocator with all guardrails!
    std::unordered_map<std::string, amp::AmpTensorRecord> cal_topo_map;
    if (have_cal) {
        for (const auto & tr : cal_reader.meta().topology.tensors) {
            cal_topo_map[tr.name] = tr;
        }
    }

    std::vector<amp::AmpAllocTensorInfo> alloc_inputs;
    alloc_inputs.reserve((size_t) n_in);
    for (int64_t tid = 0; tid < n_in; ++tid) {
        const char * cname = gguf_get_tensor_name(gf_in, tid);
        const ggml_tensor * t = ggml_get_tensor(ggml_in, cname);
        amp::AmpAllocTensorInfo info;
        info.name     = cname;
        info.ne[0]    = t->ne[0];
        info.ne[1]    = t->ne[1];
        info.ne[2]    = t->ne[2];
        info.ne[3]    = t->ne[3];
        info.src_type = t->type;
        info.layer_idx = amp::amp_parse_layer_idx(info.name);
        info.is_moe_3d = (t->ne[2] > 1 && info.name.find("_exps") != std::string::npos);

        auto cit = cal_topo_map.find(info.name);
        if (cit != cal_topo_map.end()) {
            info.role_flags = cit->second.role_flags;
            info.is_linear  = true;
        } else {
            info.role_flags = amp::amp_classify_tensor_role(info.name, t->ne[0], t->ne[1], t->ne[2]);
            // Fallback eligibility when --dry-run / --no-cal (any 2D/3D .weight that isn't 1D/conv)
            info.is_linear = (t->ne[1] > 1 && t->ne[3] == 1 && info.name.find(".weight") != std::string::npos);
        }
        alloc_inputs.push_back(std::move(info));
    }

    amp::AmpAllocOptions aopts;
    aopts.target_bpw      = target_bpw;
    aopts.vram_target_mib = vram_mib;
    aopts.target_ctx      = target_ctx;
    aopts.headed          = headed;
    aopts.embd_q8         = (embd_fmt != "keep");
    aopts.n_layers_total  = n_layers;
    aopts.n_head_kv       = n_head_kv;
    aopts.head_dim        = head_dim;

    const amp::AmpAllocResult alloc = amp::amp_allocate_mixed_precision(
        alloc_inputs,
        have_cal ? &cal_reader.meta().topology : nullptr,
        have_cal ? &cal_reader.meta().probes : nullptr,
        aopts);
    if (!alloc.ok) {
        fprintf(stderr, "ERROR: mixed-precision allocation failed: %s\n", alloc.error_msg.c_str());
        cleanup_in();
        return 2;
    }

    printf("[llama-amp-quantize] Plan for arch='%s' (%lld tensors): effective=%.3f bpw | total=%.2f GiB (budget=%.2f GiB)\n",
           arch.c_str(), (long long) n_in, alloc.effective_bpw,
           (double) alloc.total_bytes / (1024.0 * 1024.0 * 1024.0),
           (double) alloc.budget_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("[llama-amp-quantize] Format mix:");
    for (const auto & kv : alloc.format_counts) {
        printf(" %s=%u", kv.first.c_str(), kv.second);
    }
    printf("\n");

    if (dry_run) {
        if (verbose) {
            for (const auto & info : alloc_inputs) {
                const ggml_type dt = alloc.target_types.at(info.name);
                if (dt != info.src_type) {
                    printf("  %-44s [%5lld x %5lld x %3lld] %-6s -> %-11s\n",
                           info.name.c_str(), (long long) info.ne[0], (long long) info.ne[1], (long long) info.ne[2],
                           ggml_type_name(info.src_type), ggml_type_name(dt));
                }
            }
        }
        cleanup_in();
        return 0;
    }

    // 4. Compute On-the-Fly Algebraic Fold Plan (zero duplicate 60 GB GGUF copies!)
    amp::AmpFoldPlan fold_plan;
    if (enable_fold && have_cal) {
        amp::AmpFoldOptions fopts;
        std::string ferr;
        if (!amp::amp_compute_fold_plan(model_path, gf_in, ggml_in, &cal_reader,
                                        cal_reader.meta().topology, alloc.target_types, fopts, fold_plan, &ferr)) {
            fprintf(stderr, "ERROR: algebraic folding failed: %s\n", ferr.c_str());
            cleanup_in();
            return 2;
        }
        printf("[llama-amp-quantize] Folded in-memory: %u PIS norms, %u SwiGLU pairs, %u head-norms (max invariance err=%.2e)\n",
               fold_plan.n_pis_folded, fold_plan.n_swiglu_folded, fold_plan.n_head_norm_folded,
               fold_plan.max_invariance_err);
    }

    // 5. Prepare Output GGUF Metadata (including exact AIT format-2 metadata contract!)
    struct gguf_context * gf_out = gguf_init_empty();
    gguf_set_kv(gf_out, gf_in);
    const size_t align_out = gguf_get_alignment(gf_out);
    if (gguf_find_key(gf_out, "general.alignment") >= 0) {
        gguf_set_val_u32(gf_out, "general.alignment", (uint32_t) align_out);
    }
    gguf_set_val_u32(gf_out, "general.quantization_version", GGML_QNT_VERSION);
    gguf_remove_key(gf_out, "split.no");
    gguf_remove_key(gf_out, "split.count");
    gguf_remove_key(gf_out, "split.tensors.count");

    bool any_ait_110_117 = false;
    std::set<int> used_ait_types;
    std::unordered_map<ggml_type, uint64_t> bytes_by_type;

    for (const auto & info : alloc_inputs) {
        const ggml_tensor * t = ggml_get_tensor(ggml_in, info.name.c_str());
        const ggml_type dt = alloc.target_types.at(info.name);
        gguf_add_tensor(gf_out, t);
        if (dt != t->type) {
            gguf_set_tensor_type(gf_out, info.name.c_str(), dt);
        }
        if ((int) dt >= 110 && (int) dt <= 117) {
            any_ait_110_117 = true;
            used_ait_types.insert((int) dt);
        }
        bytes_by_type[dt] += (uint64_t) amp::amp_exact_tensor_nbytes(dt, t->ne[0], std::max<int64_t>(1, t->ne[1]), std::max<int64_t>(1, t->ne[2]));
    }

    if (any_ait_110_117) {
        gguf_set_val_u32(gf_out, "ait.format_version", 2u);
        for (int tt : used_ait_types) {
            const uint32_t mul = ai4_v3_aitk_mul((ggml_type) tt);
            if (mul != 0u) {
                const std::string k = "ait.multiplier." + std::to_string(tt);
                gguf_set_val_u32(gf_out, k.c_str(), mul);
            }
        }
    }

    // Set representative general.file_type based on dominant quantized byte share.
    {
        ggml_type dom = GGML_TYPE_Q8_0;
        uint64_t best = 0;
        for (const auto & kv : bytes_by_type) {
            if (ai4_v3_is_v3_type(kv.first) && kv.second > best) {
                best = kv.second;
                dom  = kv.first;
            }
        }
        uint32_t ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_Q8_0;
        if (dom == GGML_TYPE_AI65NL) ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_AI65NL;
        else if (dom == GGML_TYPE_AIF25_V3 || dom == GGML_TYPE_AIF25_V3_128) ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_AIF25_V3;
        gguf_set_val_u32(gf_out, "general.file_type", ftype_u32);
    }

    const size_t meta_size = gguf_get_meta_size(gf_out);
    const fs::path tmp_out_p = amp::make_unique_tmp_path(fs::path(out_path));
    const std::string tmp_out_path = tmp_out_p.string();
    const size_t data_off_in = gguf_get_data_offset(gf_in);

    std::ifstream fin(fs::path(model_path), std::ios::binary);
    std::ofstream fout(tmp_out_p, std::ios::binary | std::ios::trunc);
    if (!fin || !fout) {
        fprintf(stderr, "ERROR: cannot open '%s' / '%s'\n", model_path.c_str(), tmp_out_path.c_str());
        gguf_free(gf_out);
        cleanup_in();
        return 2;
    }

    auto fail_write = [&](const std::string & msg) -> int {
        fprintf(stderr, "ERROR: %s\n", msg.c_str());
        fout.close();
        std::error_code ec;
        fs::remove(tmp_out_path, ec);
        gguf_free(gf_out);
        cleanup_in();
        return 3;
    };

    if (!write_padding_zeros(fout, meta_size)) {
        return fail_write("failed writing GGUF header placeholder");
    }

    // 6. Streaming Encode + Verify Loop (with per-tensor resumable shards)
    ai4_v3_encode_opts enc_opts;
    enc_opts.ldlq_mode     = AI4_V3_LDLQ_AUTO_BLK8;
    enc_opts.mm_iters      = (quality_str == "fast") ? 0 : 2;
    enc_opts.refine_passes = (quality_str == "fast") ? 1 : 2;
    enc_opts.hess_scale    = true;
    enc_opts.verify_cpu    = verify;
    enc_opts.n_threads     = (n_threads > 0) ? n_threads : std::max(1, (int) std::thread::hardware_concurrency() / 2);

    size_t out_cursor = 0;
    uint32_t n_encoded = 0, n_resumed = 0, n_copied = 0;
    std::vector<uint8_t> raw_in, encoded_all;
    std::vector<float>   W_slice;

    // Cache last loaded Hessian group in memory (reused seamlessly by shared-input siblings e.g. q/k/v or gate/up!)
    uint32_t cached_gid = UINT32_MAX;
    amp::AmpHessGroupData cached_hess;

    for (int64_t tid = 0; tid < n_in; ++tid) {
        const auto & info = alloc_inputs[(size_t) tid];
        const ggml_tensor * t = ggml_get_tensor(ggml_in, info.name.c_str());
        const ggml_type dst_type = alloc.target_types.at(info.name);
        const int64_t K = t->ne[0];
        const int64_t M = std::max<int64_t>(1, t->ne[1]);
        const int64_t E = std::max<int64_t>(1, t->ne[2]);
        const size_t raw_bytes = ggml_nbytes(t);
        const uint64_t in_off = (uint64_t) data_off_in + (uint64_t) gguf_get_tensor_offset(gf_in, tid);

        const bool has_norm_ov = (fold_plan.norm_overrides_f32.count(info.name) > 0);
        const bool has_col_div = (fold_plan.col_div_by_tensor.count(info.name) > 0);
        const bool has_row_mul = (fold_plan.row_mul_by_tensor.count(info.name) > 0);
        const bool is_v3       = ai4_v3_is_v3_type(dst_type);

        // Fast path: untouched tensor copied verbatim byte-for-byte
        if (dst_type == t->type && !has_norm_ov && !has_col_div && !has_row_mul) {
            raw_in.resize(raw_bytes);
            fin.seekg((std::streamoff) in_off, std::ios::beg);
            fin.read(reinterpret_cast<char *>(raw_in.data()), (std::streamsize) raw_bytes);
            if (!fin || (size_t) fin.gcount() != raw_bytes) return fail_write("short read on " + info.name);

            const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
            if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                return fail_write("offset mismatch on verbatim tensor " + info.name);
            }
            const size_t pad = GGML_PAD(raw_bytes, align_out) - raw_bytes;
            fout.write(reinterpret_cast<const char *>(raw_in.data()), (std::streamsize) raw_bytes);
            if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on " + info.name);
            out_cursor += raw_bytes + pad;
            ++n_copied;
            continue;
        }

        // Folded 1D norm override (written in exact source dtype)
        if (has_norm_ov) {
            const auto & nf = fold_plan.norm_overrides_f32.at(info.name);
            std::vector<uint8_t> norm_bytes;
            if (!encode_f32_to_raw_type(nf.data(), 1, K, dst_type, nullptr, norm_bytes)) {
                return fail_write("failed encoding folded norm " + info.name);
            }
            const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
            if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                return fail_write("offset mismatch on folded norm " + info.name);
            }
            const size_t pad = GGML_PAD(norm_bytes.size(), align_out) - norm_bytes.size();
            fout.write(reinterpret_cast<const char *>(norm_bytes.data()), (std::streamsize) norm_bytes.size());
            if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on norm " + info.name);
            out_cursor += norm_bytes.size() + pad;
            ++n_encoded;
            continue;
        }

        const size_t expected_out_bytes = amp::amp_exact_tensor_nbytes(dst_type, K, M, E);
        const fs::path shard_p = shard_dir / (amp::sanitize_tensor_filename(info.name) + ".shard");

        if (do_resume && try_load_shard(shard_p, dst_type, K, M, E, expected_out_bytes, encoded_all)) {
            const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
            if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                return fail_write("offset mismatch on resumed tensor " + info.name);
            }
            const size_t pad = GGML_PAD(encoded_all.size(), align_out) - encoded_all.size();
            fout.write(reinterpret_cast<const char *>(encoded_all.data()), (std::streamsize) encoded_all.size());
            if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on resumed " + info.name);
            out_cursor += encoded_all.size() + pad;
            ++n_resumed;
            if (verbose) {
                printf("  [RESUME] %-42s [%5lld x %5lld x %3lld] -> %s\n",
                       info.name.c_str(), (long long) K, (long long) M, (long long) E, ggml_type_name(dst_type));
            }
            continue;
        }

        // Read source tensor payload
        raw_in.resize(raw_bytes);
        fin.seekg((std::streamoff) in_off, std::ios::beg);
        fin.read(reinterpret_cast<char *>(raw_in.data()), (std::streamsize) raw_bytes);
        if (!fin || (size_t) fin.gcount() != raw_bytes) return fail_write("short read on " + info.name);

        // Load Hessian group from .ampcal (with 1-group cache for shared-input siblings!)
        const uint32_t gid = have_cal ? cal_reader.find_group_for_tensor(info.name) : UINT32_MAX;
        bool has_group_h = false;
        if (gid != UINT32_MAX) {
            if (gid != cached_gid) {
                std::string herr;
                if (!cal_reader.load_hess_group(gid, cached_hess, &herr)) {
                    return fail_write("failed loading Hessian group for " + info.name + ": " + herr);
                }
                cached_gid = gid;
            }
            has_group_h = (cached_hess.K == K);
        }

        if (is_v3 && have_cal && !has_group_h && !allow_unwt) {
            return fail_write("missing Hessian in .ampcal for '" + info.name + "' (refusing silent unweighted fallback; pass --allow-unweighted to override)");
        }

        const size_t slice_in_bytes  = (size_t) M * ggml_row_size(t->type, K);
        const size_t slice_out_bytes = expected_out_bytes / (size_t) E;
        encoded_all.resize(expected_out_bytes);

        double sum_sqnr = 0.0;
        double min_cos_all = 1.0;

        for (int64_t e = 0; e < E; ++e) {
            if (!convert_raw_slice_to_f32(t->type, raw_in.data() + (size_t) e * slice_in_bytes, M, K, W_slice)) {
                return fail_write("dequant to FP32 failed on " + info.name);
            }

            std::vector<double> H_full, h_diag;
            if (has_group_h) {
                amp::AmpCalReader::reconstruct_slice_hess(cached_hess, (E > 1 ? e : -1), H_full, h_diag);
            }

            // Apply on-the-fly in-memory algebraic folds (updates W_slice AND H_full/h_diag consistently!)
            if (has_col_div || has_row_mul) {
                amp::amp_apply_fold_to_slice(
                    fold_plan, info.name, (E > 1 ? e : -1), M, K,
                    W_slice.data(),
                    H_full.empty() ? nullptr : H_full.data(),
                    h_diag.empty() ? nullptr : h_diag.data());
            }

            uint8_t * dst_slice = encoded_all.data() + (size_t) e * slice_out_bytes;

            if (!is_v3) {
                // Standard ggml quant (Q8_0, Q6_K, or rescaled BF16/F16/F32)
                std::vector<float> imat_f32;
                if (!h_diag.empty()) {
                    imat_f32.resize((size_t) K);
                    for (int64_t c = 0; c < K; ++c) imat_f32[(size_t) c] = (float) std::max(0.0, h_diag[(size_t) c]);
                }
                std::vector<uint8_t> tmp_std;
                if (!encode_f32_to_raw_type(W_slice.data(), M, K, dst_type,
                                            imat_f32.empty() ? nullptr : imat_f32.data(), tmp_std) ||
                    tmp_std.size() != slice_out_bytes) {
                    return fail_write("standard encode failed on " + info.name);
                }
                std::memcpy(dst_slice, tmp_std.data(), slice_out_bytes);
                continue;
            }

            // AmpInt+ v1 GPU/CPU Encode with safe adaptive damping ladder (0.025/0.05 -> 0.10 -> 0.25)
            const int rb = ai4_v3_rot_size(dst_type, K);
            const bool has_any_h = !H_full.empty() || !h_diag.empty();
            const double floor_cos = min_cos_floor_for_type(dst_type, has_any_h);

            std::vector<double> damp_ladder;
            if (!has_any_h) {
                damp_ladder = { -1.0 };
            } else {
                // Pick 0.025 when diagonal is balanced, else 0.05, with monotonic fallback on Cholesky/cos failure
                double init_d = 0.05;
                if (!h_diag.empty()) {
                    std::vector<double> pos;
                    pos.reserve((size_t) K);
                    for (double v : h_diag) if (std::isfinite(v) && v > 0.0) pos.push_back(v);
                    if (!pos.empty()) {
                        std::nth_element(pos.begin(), pos.begin() + pos.size() / 2, pos.end());
                        const double med = pos[pos.size() / 2];
                        const double mx  = *std::max_element(pos.begin(), pos.end());
                        if (med > 0.0 && (mx / med) <= 500.0) init_d = 0.025;
                    }
                }
                damp_ladder = { init_d, 0.10, 0.25 };
            }

            bool slice_ok = false;
            ai4_v3_verify_stats vstat;
            for (size_t di = 0; di < damp_ladder.size(); ++di) {
                const double cur_damp = damp_ladder[di];
                ai4_v3_hess_plan plan;
                const ai4_v3_hess_plan * plan_ptr = nullptr;

                if (cur_damp >= 0.0) {
                    bool plan_ok = false;
                    if (!H_full.empty()) {
#ifdef GGML_USE_CUDA
                        if (!cpu_only) {
                            plan_ok = ai4_v3_build_hess_plan_gpu_fp64(H_full.data(), K, rb, dst_type, cur_damp, nullptr, plan);
                        } else
#endif
                        {
                            plan_ok = ai4_v3_build_hess_plan_fp64(H_full.data(), K, rb, dst_type, cur_damp, nullptr, plan);
                        }
                    } else if (!h_diag.empty()) {
                        plan_ok = ai4_v3_build_hess_plan_diag_fp64(h_diag.data(), K, rb, dst_type, cur_damp, nullptr, plan);
                    }
                    if (!plan_ok) continue;
                    plan_ptr = &plan;
                }

                ai4_v3_encode_opts o = enc_opts;
                o.ldlq_damp = std::max(0.0, cur_damp);
                o.min_cos   = floor_cos;

                bool enc_ok = false;
#ifdef GGML_USE_CUDA
                if (!cpu_only) {
                    float gpu_ms = 0.0f;
                    enc_ok = (ai4_v3_cuda_encode_tensor_ex(dst_type, W_slice.data(), M, K, plan_ptr, nullptr, o, dst_slice, slice_out_bytes, &gpu_ms) == 0);
                } else
#endif
                {
                    enc_ok = ai4_v3_cpu_encode_tensor_ex(dst_type, W_slice.data(), M, K, plan_ptr, nullptr, o, dst_slice, slice_out_bytes);
                }
                if (!enc_ok) continue;

                if (!verify) {
                    slice_ok = true;
                    break;
                }

                // 100% ALL-SLAB CPU roundtrip verification (NaN check + per-format cosine floor)!
                vstat = ai4_v3_verify_dequant_cpu(dst_type, W_slice.data(), dst_slice, slice_out_bytes, M, K, floor_cos, /*check_all_slabs=*/true);
                if (vstat.ok && vstat.nan_count == 0) {
                    slice_ok = true;
                    break;
                }
            }

            if (!slice_ok) {
                return fail_write("encode/verification failed on '" + info.name + "' slice " + std::to_string(e) +
                                  " (min_cos=" + std::to_string(vstat.min_cos) + ", NaNs=" + std::to_string(vstat.nan_count) + ")");
            }
            if (verify) {
                sum_sqnr    += vstat.sqnr_db;
                min_cos_all  = std::min(min_cos_all, vstat.min_cos);
            }
        }

        // Persist integrity-checked checkpoint shard for Ctrl-C resumability!
        if (!save_shard_atomic(shard_p, dst_type, K, M, E, encoded_all)) {
            fprintf(stderr, "WARNING: failed saving resume shard for '%s'\n", info.name.c_str());
        }

        const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
        if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
            return fail_write("GGUF payload offset mismatch on " + info.name);
        }
        const size_t pad = GGML_PAD(encoded_all.size(), align_out) - encoded_all.size();
        fout.write(reinterpret_cast<const char *>(encoded_all.data()), (std::streamsize) encoded_all.size());
        if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on " + info.name);
        out_cursor += encoded_all.size() + pad;
        ++n_encoded;

        if (verbose || is_v3) {
            printf("  [%3lld/%3lld] %-40s [%5lld x %5lld x %3lld] %-5s -> %-11s | cos=%.4f | %.2f -> %.2f MiB\n",
                   (long long) (tid + 1), (long long) n_in, info.name.c_str(),
                   (long long) K, (long long) M, (long long) E,
                   ggml_type_name(t->type), ggml_type_name(dst_type),
                   verify ? min_cos_all : 0.0,
                   (double) raw_bytes / (1024.0 * 1024.0),
                   (double) encoded_all.size() / (1024.0 * 1024.0));
            fflush(stdout);
        }
    }

    // 7. Backpatch Final GGUF Header Metadata & Close
    std::vector<uint8_t> meta_buf(meta_size);
    if (gguf_get_meta_size(gf_out) != meta_size) {
        return fail_write("GGUF metadata size changed unexpectedly");
    }
    gguf_get_meta_data(gf_out, meta_buf.data());
    fout.seekp(0, std::ios::beg);
    fout.write(reinterpret_cast<const char *>(meta_buf.data()), (std::streamsize) meta_size);
    fout.flush();
    const bool write_ok = fout.good();
    fout.close();

    gguf_free(gf_out);
    cleanup_in();

    if (!write_ok) {
        std::error_code ec;
        fs::remove(tmp_out_path, ec);
        fprintf(stderr, "ERROR: failed flushing output GGUF header\n");
        return 3;
    }

    // 8. Live 64-Token Forward-Pass Smoke Verification BEFORE Atomic Rename!
    if (verify && smoke_toks > 0) {
        std::string serr;
        if (!run_live_smoke_check(tmp_out_path, smoke_toks, ngl, n_threads, cpu_only, serr)) {
            std::error_code ec;
            fs::remove(tmp_out_path, ec);
            fprintf(stderr, "ERROR: %s (deleted broken temporary output)\n", serr.c_str());
            return 4;
        }
    }

    // 9. Atomic Final Rename & Optional Cleanup
    std::string rerr;
    if (!amp::atomic_replace_file(tmp_out_path, out_path, &rerr)) {
        fprintf(stderr, "ERROR: failed renaming '%s' -> '%s': %s\n", tmp_out_path.c_str(), out_path.c_str(), rerr.c_str());
        return 5;
    }

    work_lock.unlock();
    if (!keep_work && !work_dir.empty()) {
        std::error_code ec;
        fs::remove_all(work_dir, ec);
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    printf("[llama-amp-quantize] DONE in %.1f s | encoded=%u resumed=%u copied=%u | %.2f GiB -> %s\n",
           elapsed, n_encoded, n_resumed, n_copied,
           (double) (meta_size + out_cursor) / (1024.0 * 1024.0 * 1024.0),
           out_path.c_str());
    return 0;
}
