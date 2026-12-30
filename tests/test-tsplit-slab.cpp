// -sm tensor on weights that are stored in blocks of rows (AI+ formats), on two CPU devices (no card needed):
//   every device must hold the bytes that decode to its own columns or rows of the matrix. Each format is cut
//   unevenly over two devices, and the slice of each device is decoded alone and compared bit for bit with the same part of
//   the whole matrix; reading the matrix back must give the bytes of the file.
// With two cards and LLAMA_TEST_TWO_CARDS=1 a small model is also run with some of the formats: the logits of two cards
// against one, and the formats that cannot be cut along the row must be refused before loading.

#include "ggml.h"
#include "ggml-ai4-decode.h"
#include "ggml-aitvl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "test-kv-writer.h"
#include "../src/llama-arch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) \
    do { \
        const bool ok_ = (cond); \
        g_fail += !ok_; \
        std::printf("%s ", ok_ ? "ok  " : "FAIL"); \
        std::printf(__VA_ARGS__); \
        std::putchar('\n'); \
        std::fflush(stdout); \
    } while (0)

static std::vector<float> random_matrix(int64_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> v(n);
    for (float & x : v) {
        x = dist(rng);
    }
    return v;
}

static bool decode(ggml_type type, const uint8_t * data, int64_t n_rows, int64_t n_per_row, std::vector<float> & y) {
    y.assign(n_rows*n_per_row, 0.0f);
    for (int64_t g = 0; g < n_rows/16; ++g) {
        if (!ggml_ai4_dequantize_slab(type, data, n_per_row, g, y.data() + g*16*n_per_row)) {
            return false;
        }
    }
    return true;
}

// a matrix of n_rows x n_per_row in this format
static std::vector<uint8_t> make_matrix(ggml_type type, int64_t n_rows, int64_t n_per_row, uint32_t seed) {
    std::vector<uint8_t> q(ggml_row_size(type, n_per_row)*n_rows);
    // some encoders are slow and the older trellis formats have none here, but nearly every code is a valid one: random
    // bytes, with the row scales (FP16 or F32) finite and below 2
    std::mt19937 rng(seed);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = (uint8_t) (rng() & (i % 2 ? 0xbf : 0xff));
    }
    std::vector<float> y;
    if (decode(type, q.data(), n_rows, n_per_row, y)) {
        return q;
    }
    // the decoder checks more than that: encode a matrix
    const std::vector<float> x = random_matrix(n_rows*n_per_row, seed);
    if (type == GGML_TYPE_AIF175_U2) {
        const size_t slab = ggml_ai4_slab_nbytes(type, n_per_row);
        for (int64_t g = 0; g < n_rows/16; ++g) {
            GGML_ASSERT(ggml_aif175_quantize_slab(x.data() + g*16*n_per_row, n_per_row, q.data() + g*slab, slab));
        }
    } else {
        const std::vector<float> imatrix(n_per_row, 1.0f);
        ggml_quantize_chunk(type, x.data(), q.data(), 0, n_rows, n_per_row, imatrix.data());
    }
    return q;
}

// two buffer types over the CPU one that note where the slice of their device lies
static ggml_backend_buffer_t g_last[2];

template <int DEV> static ggml_backend_buffer_t alloc_noted(ggml_backend_buffer_type_t, size_t size) {
    return g_last[DEV] = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
}

static ggml_backend_meta_split_state g_cut;

static ggml_backend_meta_split_state get_cut(const ggml_tensor *, void *) {
    return g_cut;
}

struct split_device {
    ggml_backend_buffer_type   simple[2];
    ggml_backend_dev_t         dev;
    ggml_backend_buffer_type_t buft;

    split_device() {
        ggml_backend_dev_t cpu     = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t devs[2] = { cpu, cpu };
        simple[0] = simple[1] = *ggml_backend_dev_buffer_type(cpu);
        simple[0].device = simple[1].device = cpu;
        simple[0].iface.alloc_buffer   = alloc_noted<0>;
        simple[1].iface.alloc_buffer   = alloc_noted<1>;
        simple[0].iface.alloc_buffer_n = simple[1].iface.alloc_buffer_n = nullptr;
        ggml_backend_buffer_type_t bufts[2] = { &simple[0], &simple[1] };
        dev  = ggml_backend_meta_device(devs, 2, get_cut, nullptr);
        buft = ggml_backend_meta_buffer_type_from_simple(dev, bufts, 2);
    }
};

static void test_cut(split_device & sd, ggml_type type, int axis, int64_t unit, int64_t K, int64_t M, bool two_segments, int64_t n_mats) {
    const std::vector<uint8_t> one = make_matrix(type, M, K, 1 + (uint32_t) type);
    std::vector<float> whole;
    if (!decode(type, one.data(), M, K, whole)) {
        CHECK(false, "%s: cannot decode %d x %d", ggml_type_name(type), (int) K, (int) M);
        return;
    }
    std::vector<uint8_t> file;
    for (int64_t i = 0; i < n_mats; ++i) {
        file.insert(file.end(), one.begin(), one.end());
    }

    // device 0 gets one unit and device 1 two, of each segment
    const int64_t n_seg = two_segments ? 2 : 1;
    g_cut = {};
    g_cut.axis       = (ggml_backend_meta_split_axis) axis;
    g_cut.n_segments = (uint32_t) n_seg;
    for (int64_t s = 0; s < n_seg; ++s) {
        g_cut.nr[s]         = 1;
        g_cut.ne[2*s + 0]   = unit;
        g_cut.ne[2*s + 1]   = 2*unit;
    }

    ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor  * t   = ggml_new_tensor_3d(ctx, type, K, M, n_mats);
    ggml_set_name(t, "w");
    g_last[0] = g_last[1] = nullptr;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, sd.buft);
    GGML_ASSERT(buf != nullptr && g_last[0] != nullptr && g_last[1] != nullptr && ggml_nbytes(t) == file.size());
    ggml_backend_tensor_set(t, file.data(), 0, file.size());

    bool same = true;
    for (int j = 0; j < 2; ++j) {
        const int64_t Kj = axis == 0 ? n_seg*(j + 1)*unit : K;
        const int64_t Mj = axis == 1 ? n_seg*(j + 1)*unit : M;
        const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(g_last[j]);
        std::vector<float> part;
        for (int64_t i = 0; i < n_mats; ++i) {
            same = same && decode(type, base + i*ggml_row_size(type, Kj)*Mj, Mj, Kj, part);
            for (int64_t m = 0; same && m < Mj; ++m) {
                for (int64_t s = 0; s < (axis == 0 ? n_seg : 1); ++s) {
                    // position of this piece in the slice and in the whole matrix
                    const int64_t len = axis == 0 ? (j + 1)*unit : K;
                    const int64_t k0  = axis == 0 ? (3*s + j)*unit : 0;
                    const int64_t m0  = axis == 1 ? (3*(m/((j + 1)*unit)) + j)*unit + m % ((j + 1)*unit) : m;
                    same = same && memcmp(&part[m*Kj + s*len], &whole[m0*K + k0], len*sizeof(float)) == 0;
                }
            }
        }
    }
    std::vector<uint8_t> back(file.size());
    ggml_backend_tensor_get(t, back.data(), 0, back.size());
    CHECK(same && back == file, "%-14s cut along the %s, %d segment(s), %d matrices: slices %s, read back %s", ggml_type_name(type),
            axis == 0 ? "row   " : "column", (int) n_seg, (int) n_mats, same ? "right" : "WRONG", back == file ? "right" : "WRONG");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// ---- a small model on two cards ----

static std::string g_log;

static void log_keep(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        g_log += text;
    }
}

static constexpr uint32_t n_vocab = 64, n_embd = 512, n_ff = 1536, n_layer = 2, n_head = 8;

static std::string write_model(ggml_type type) {
    gguf_context * gctx = gguf_init_empty();
    test_kv_writer kw(LLM_ARCH_LLAMA, gctx);
    kw.add_kv(LLM_KV_GENERAL_ARCHITECTURE, llm_arch_name(LLM_ARCH_LLAMA));
    kw.add_kv(LLM_KV_VOCAB_SIZE, n_vocab);
    kw.add_kv(LLM_KV_CONTEXT_LENGTH, (uint32_t) 256);
    kw.add_kv(LLM_KV_EMBEDDING_LENGTH, n_embd);
    kw.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    kw.add_kv(LLM_KV_BLOCK_COUNT, n_layer);
    kw.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
    kw.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head);
    kw.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    kw.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, n_embd/n_head);
    kw.add_kv(LLM_KV_ROPE_FREQ_BASE, 10000.0f);
    kw.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> tokens(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    kw.add_kv(LLM_KV_TOKENIZER_LIST, tokens);
    kw.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(n_vocab, 0.0f));
    gguf_set_val_u32(gctx, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gctx, "tokenizer.ggml.eos_token_id", 2);

    ggml_init_params ip = { 256*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    uint32_t seed = 7;
    auto add = [&](const std::string & name, int64_t ne0, int64_t ne1, ggml_type tt = GGML_TYPE_F32) {
        ggml_tensor * t = ne1 ? ggml_new_tensor_2d(ctx, tt, ne0, ne1) : ggml_new_tensor_1d(ctx, tt, ne0);
        ggml_set_name(t, name.c_str());
        std::vector<float> x = random_matrix(ggml_nelements(t), seed++);
        if (ne1 == 0) {
            std::fill(x.begin(), x.end(), 1.0f);
        }
        if (tt == GGML_TYPE_F32) {
            memcpy(t->data, x.data(), ggml_nbytes(t));
        } else {
            const std::vector<uint8_t> q = make_matrix(tt, ne1, ne0, seed++);
            GGML_ASSERT(q.size() == ggml_nbytes(t));
            memcpy(t->data, q.data(), q.size());
        }
        gguf_add_tensor(gctx, t);
    };
    add("token_embd.weight",  n_embd, n_vocab);
    add("output_norm.weight", n_embd, 0);
    add("output.weight",      n_embd, n_vocab);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add(p + "attn_norm.weight",   n_embd, 0);
        add(p + "attn_q.weight",      n_embd, n_embd);
        add(p + "attn_k.weight",      n_embd, n_embd);
        add(p + "attn_v.weight",      n_embd, n_embd);
        add(p + "attn_output.weight", n_embd, n_embd);
        add(p + "ffn_norm.weight",    n_embd, 0);
        add(p + "ffn_gate.weight",    n_embd, n_ff, type);
        add(p + "ffn_up.weight",      n_embd, n_ff, type);
        add(p + "ffn_down.weight",    n_ff, n_embd, type);
    }
    const std::string path = (std::filesystem::temp_directory_path() /
        ("test-tsplit-slab-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    GGML_ASSERT(gguf_write_to_file(gctx, path.c_str(), false));
    ggml_free(ctx);
    gguf_free(gctx);
    return path;
}

static llama_model * load(const std::string & path, llama_split_mode mode, bool one_card = false) {
    ggml_backend_dev_t one[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU), nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices      = one_card ? one : nullptr;
    mp.n_gpu_layers = 99;
    mp.split_mode   = mode;
    g_log.clear();
    return llama_model_load_from_file(path.c_str(), mp);
}

static std::vector<float> logits(llama_model * model) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = 128;
    cp.n_batch = cp.n_ubatch = 64;
    llama_context * ctx = llama_init_from_model(model, cp);
    std::vector<float> res;
    if (!ctx) {
        return res;
    }
    std::vector<llama_token> tok(48);
    for (size_t i = 0; i < tok.size(); ++i) {
        tok[i] = (llama_token) (3 + (i*13) % (n_vocab - 3));
    }
    // a prompt, then a few single tokens: wide and narrow products take different kernels
    llama_batch b = llama_batch_get_one(tok.data(), (int32_t) tok.size());
    for (int step = 0; step < 4 && llama_decode(ctx, b) == 0; ++step) {
        const float * l = llama_get_logits_ith(ctx, -1);
        res.insert(res.end(), l, l + n_vocab);
        tok[0] = (step*17 + 9) % n_vocab;
        b = llama_batch_get_one(tok.data(), 1);
    }
    llama_free(ctx);
    return res;
}

// relative error of the logits of a against b, 1 if one is missing
static double logits_error(llama_model * ma, llama_model * mb) {
    const std::vector<float> a = ma ? logits(ma) : std::vector<float>(), b = mb ? logits(mb) : std::vector<float>();
    if (a.size() != 4*n_vocab || a.size() != b.size()) {
        return 1.0;
    }
    double err = 0.0, ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        err += ((double) a[i] - b[i])*((double) a[i] - b[i]);
        ref += (double) b[i]*b[i];
    }
    return std::sqrt(err/ref);
}

// The cards add the parts of a cut product up with BF16 numbers unless told otherwise. On this random model that rounding alone
// moves the logits of every quantized format by 0.01 to 0.035, as much as another ubatch does on one card, so the test runs with F32
// numbers (see main). Measured then, 6 models each on two RTX 3090: AIT4_U2_512 0.000000, AIT5V_U2_512 up to 0.0001,
// AIT4V_U2_512 up to 0.0018. Weights that are cut in the wrong place: 1.3
static constexpr double max_logits_error = 0.005;

static void test_cards(ggml_type type) {
    const std::string path = write_model(type);
    llama_model * m1 = load(path, LLAMA_SPLIT_MODE_NONE);
    CHECK(m1 != nullptr, "%s: a small model loads on one card %s", ggml_type_name(type), g_log.c_str());
    llama_model * m2 = load(path, LLAMA_SPLIT_MODE_TENSOR);
    if (ggml_is_aitvl(type)) {
        CHECK(m2 == nullptr && g_log.find("'blk.0.ffn_down.weight'") != std::string::npos && g_log.find("use -sm layer") != std::string::npos,
                "%s: refused on two cards: %s", ggml_type_name(type), g_log.c_str());
        // nothing is cut when one card is all there is
        m2 = load(path, LLAMA_SPLIT_MODE_TENSOR, true);
        const double err = logits_error(m2, m1);
        CHECK(err < max_logits_error, "%s: -sm tensor on one card, relative error %.6f %s", ggml_type_name(type), err, g_log.c_str());
    } else {
        const double err = logits_error(m2, m1);
        CHECK(err < max_logits_error, "%s: logits of two cards against one, relative error %.6f %s", ggml_type_name(type), err, g_log.c_str());
    }
    llama_model_free(m1);
    llama_model_free(m2);
    std::filesystem::remove(path);
}

int main() {
    const char * cards     = std::getenv("LLAMA_TEST_TWO_CARDS");
    const bool   two_cards = cards && std::strcmp(cards, "1") == 0;
    if (two_cards) { // before the cards start up: the sums between them in F32
#ifdef _WIN32
        _putenv_s("GGML_CUDA_AR_BF16_THRESHOLD", "0");
#else
        setenv("GGML_CUDA_AR_BF16_THRESHOLD", "0", 1);
#endif
    }
    llama_backend_init();
    {
        split_device sd;
        GGML_ASSERT(sd.buft != nullptr);
        int n_types = 0;
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const ggml_type type = (ggml_type) i;
            const int64_t blck = ggml_blck_size(type);
            if (blck <= 0 || ggml_type_size(type) == 0 || ggml_ai4_slab_nbytes(type, 3840*8) == 0) {
                continue; // not stored in blocks of rows
            }
            n_types++;
            // the cut unit of the row: whole blocks and whole rotations; the 32-row tiles of the first formats need 1024, and
            // 1024 rows hold their column scales
            const bool    tiles = type == GGML_TYPE_AIT2 || type == GGML_TYPE_AIT3 || type == GGML_TYPE_AIT4 || type == GGML_TYPE_AIT2P;
            const int64_t unit  = tiles ? 1024 : std::lcm<int64_t>(256, blck);
            const int64_t M     = tiles ? 1024 : 32;
            if (!ggml_is_aitvl(type)) { // these cannot be cut along the row, llama refuses them (see test_cards)
                test_cut(sd, type, 0, unit, 3*unit, M, false, 1);
                test_cut(sd, type, 0, unit, 6*unit, M, true,  1);
                test_cut(sd, type, 0, unit, 3*unit, M, false, 2);
            }
            if (!tiles) {
                test_cut(sd, type, 1, 16, unit, 48, false, 1);
                test_cut(sd, type, 1, 16, unit, 96, true,  1);
            }
        }
        CHECK(n_types >= 20, "%d formats are stored in blocks of rows", n_types);
    }

    if (two_cards) {
        llama_log_set(log_keep, nullptr);
        for (ggml_type type : { GGML_TYPE_AIT4_U2_512, GGML_TYPE_AIT5V_U2_512, GGML_TYPE_AIT4V_U2_512, GGML_TYPE_AIT2V, GGML_TYPE_AIT25V,
                GGML_TYPE_AIT3V, GGML_TYPE_AIT35V, GGML_TYPE_AIT175V, GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2, GGML_TYPE_AIT25V2 }) {
            test_cards(type);
        }
    }
    llama_backend_free();
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
