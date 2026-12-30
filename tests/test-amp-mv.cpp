// The Ampere paths of plain weights must not be less accurate than the generic kernels: one-row mat-vecs (ggml-cuda/amp-mv.cuh), 2 to 8 rows
// (amp-mt.cuh, amp-mq8.cuh), prompt mat-muls (amp-mm.cuh), decode and prompt attention (amp-attn.cuh, amp-fa.cuh).
//
// Every case runs a small graph on the GPU backend twice, in forked children (the switches are read once per process): with
// GGML_CUDA_AMP_MV, _MT, _MQ8, _MM, _ME, _Q8S, _ATTN, _FA and GGML_CUDA_ROUTERT_V2 = 0 and with the defaults. The reference is the same graph on the CPU backend with the weights dequantized to F32, so
// it has no activation quantization. Reported per output: NMSE of the old path, of the new path and of the CPU backend with the
// quantized weights. One product (mv, glu) fails if the new NMSE is more than 1% above the old one: both quantize the same activation.
// The outputs of a layer sit behind several quantizations whose roundings differ, so one case scatters by +-25%: they fail together,
// if the geometric mean of new/old is above 1.03, or alone above 1.5.
//   mv    y = W x + b                        glu   y = GLU(Wg x, Wu x)      x: `cols` rows
//   qkv   three products of one x with 2 to 8 rows (amp-mt.cuh), Q of `rows`, K and V of hkv rows, V in the gate type
//   layer o = Wo a (+ b) + r, norm, GLU FFN + o, norm, Q / K / V with bias, rotation, F16 cache writes: every launch of the path
//   attn  `cols` query tokens against F16 K / V: head size K, rows cells, masks with holes; fails above 1.25 x the generic kernel.
//         With a gate type: also o = Wo y, whose activation the attention launch writes
//   moe   norm, F32 router with softmax and top 8 of hkv experts, GLU experts, weighted sum + residual; `gate` is the type of the down
//         projection. Judged like layer: the activation is quantized twice
//   heads a prompt's Q and K: RMS norm over heads of `head` values, rotation (mask 1: YaRN, 2: frequency factors), cache writes of K and V (amp-qkp.cuh)
//   With a cache type the layer writes K and V behind the rotation of an SJ-KVaRN cache, with a head size also behind norms of Q and K
//   sj    a decode step of `cols` tokens on an SJ-KVaRN 4/4 cache of 128-wide head pairs: K records and `rows` cells of `type` behind them (amp-sj.cuh),
//         queries packed, rotated, two half attentions, rotated back and joined; judged like attn
// Needs a CUDA device, skips without one.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-inksj.h"
#include "ggml-fa-mask.h"
#include "ggml-inksjd128.h"
#include "../ggml/src/ggml-sjkvarn.h"
#include "../src/llama-kv-tier.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
int main() {
    printf("test-amp-mv: needs fork, skipped\n");
    return 0;
}
#else
#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>

struct test_def {
    std::string kind;
    ggml_type   type;
    int64_t     K;
    int64_t     rows;
    int         rope; // GGML_ROPE_TYPE_NORMAL / NEOX, -1: none
    bool        bias;
    ggml_type   gate = GGML_TYPE_COUNT; // weight type of the GLU gate, COUNT = type
    int         hkv = 0; // attn: KV heads, query heads per KV head, mask pattern
    int         r   = 0;
    int         mask = 0;
    int64_t     cols = 1; // mv, glu: rows of x, attn: query tokens
    int64_t     streams = 1; // attn: users with a cache of their own
    int         head = 0; // layer: size of a head whose Q and K get an RMS norm, with an attention at the end; 0 = heads of 128 without either
    ggml_type   cache = GGML_TYPE_COUNT; // layer: K and V rotated for an SJ-KVaRN cache, rows of this type
    int         loud = 0; // attn, sj, sjw: 1 = logits of several hundred and one visible cell in 16, 2 = such logits on the first cells of a cache (sj, sjw) or on the end and the beginning of a ring (attn)
    int         tier = 0; // sj, sjw: the records in a tiered buffer in its last stage, 10 x percent of the strips the card has room for + runs of the graph
    int         arc  = 0; // the ring of a sliding window of so many cells. attn, kvq: the mask is marked as one, sj, sjw: the descriptor says where they lie (GGML_INKSJ_DESC_FLAG_ARC)
};

// a prompt's attention whose output projection takes the 8-bit rows from the attention itself
static bool prompt_act(const test_def & c) {
    return (c.kind == "attn" || c.kind == "sj") && c.cols*c.streams >= 96 && c.cols >= 96 && c.gate != GGML_TYPE_COUNT;
}

// command line: only cases of these kinds and weight types, e.g. "test-amp-mv layer q4_0 iq4_nl"; "order-q8": the kind eqkv with GGML_CUDA_AMP_ORDER_Q8
static std::vector<std::string> only;

static bool wanted(const test_def & c) {
    bool kind = true, type = true, has_kind = false, has_type = false;
    for (const std::string & o : only) {
        if (o == "mv" || o == "glu" || o == "qkv" || o == "layer" || o == "attn" || o == "moe" || o == "heads" || o == "sj" || o == "sjw" || o == "kvq" || o == "mlp" || o == "rows" || o == "gated" || o == "post" || o == "ple" || o == "eqkv" || o == "mla" || o == "mlaf" || o == "mlab") {
            has_kind = has_kind || o == c.kind;
            kind = false;
        } else {
            has_type = has_type || o == ggml_type_name(c.type);
            type = false;
        }
    }
    return (kind || has_kind) && (type || has_type);
}

static std::vector<test_def> all_cases();

static std::vector<test_def> cases() {
    std::vector<test_def> out;
    for (const test_def & c : all_cases()) {
        if (wanted(c)) {
            out.push_back(c);
        }
    }
    if (const char * e = getenv("TEST_AMP_MV_FROM")) { // without the first ones: new cases go to the end, so a reference file can be extended. -n: the last n
        const int n = atoi(e) < 0 ? std::max(0, (int) out.size() + atoi(e)) : atoi(e);
        out.erase(out.begin(), out.begin() + std::min<size_t>(n, out.size()));
    }
    return out;
}

static std::vector<test_def> all_cases() {
    std::vector<test_def> out;
    for (ggml_type t : { GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL,
                         GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S }) {
        for (int64_t K : { 256, 1024, 3072, 3584, 5120, 18944 }) {
            out.push_back({ "mv",  t, K, K > 8192 ? 512 : 1024, 0, false });
        }
        out.push_back({ "mv",  t, 3584, 777,  0, true  });
        out.push_back({ "glu", t, 3584, 2048, 0, false });
        out.push_back({ "glu", t, 5120, 1024, 0, false });
        out.push_back({ "layer", t, 1024, 2816, GGML_ROPE_TYPE_NORMAL, false });
        out.push_back({ "layer", t, 3584, 4608, GGML_ROPE_TYPE_NEOX,   true  });
    }
    // rows of any number of 32-value blocks: 2880 columns are 1530 bytes (MXFP4, any byte offset) and 3060 bytes (Q8_0)
    for (ggml_type t : { GGML_TYPE_MXFP4, GGML_TYPE_Q8_0 }) {
        for (int64_t K : { 256, 288, 1024, 2880, 4096, 18944 }) {
            if (t == GGML_TYPE_MXFP4 || K % 256 != 0) {
                out.push_back({ "mv", t, K, K > 8192 ? 512 : 1024, 0, false });
            }
        }
        out.push_back({ "mv",  t, 2880, 777,  0, true  });
        out.push_back({ "glu", t, 2880, 2048, 0, false });
    }
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
        for (ggml_type g : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
            if (g != t) {
                out.push_back({ "glu",   t, 5120, 1024, 0, false, g });
                out.push_back({ "layer", t, 1024, 2816, GGML_ROPE_TYPE_NORMAL, false, g });
            }
        }
    }
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS }) { // SJ-KVaRN rows
        for (ggml_type s : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
            const bool neox = s == GGML_TYPE_Q8_0;
            out.push_back({ "layer", t, neox ? 4096 : 2048, 2816, neox ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL, neox, t == GGML_TYPE_Q4_K ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT, 0, 0, 0, 1, 1, 0, s });
        }
    }
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_0 }) {
        for (int head : { 64, 128 }) {
            for (int rope : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX }) {
                out.push_back({ "layer", t, 2048, 2816, rope, rope == GGML_ROPE_TYPE_NORMAL, t == GGML_TYPE_Q4_K && head == 128 ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT, 0, 0, 0, 1, 1, head });
            }
        }
    }
    out.push_back({ "layer", GGML_TYPE_Q4_K, 2048, 2816, -1, false, GGML_TYPE_COUNT, 0, 0, 0, 1, 1, 128 }); // norms without a rotation
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS }) {
        for (int64_t n : { 2, 3, 4, 5, 8 }) {
            out.push_back({ "mv",  t, 3584, 1000, 0, n % 2 == 0, GGML_TYPE_COUNT, 0, 0, 0, n });
            out.push_back({ "mv",  t, n == 3 ? 18944 : 1280, 512, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
            out.push_back({ "glu", t, 3072, 1024, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
        }
        for (int64_t n : { 64, 200, 512 }) {
            out.push_back({ "mv",  t, 3584, 1000, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
            out.push_back({ "mv",  t, n == 200 ? 18944 : 1280, 300, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
        }
    }
    for (int64_t n : { 2, 3, 4, 5, 8 }) {
        out.push_back({ "mv",  GGML_TYPE_Q8_0, 3584, 1000, 0, n % 2 == 0, GGML_TYPE_COUNT, 0, 0, 0, n });
        out.push_back({ "mv",  GGML_TYPE_Q8_0, n == 3 ? 18944 : 1280, n == 4 ? 4608 : n == 5 ? 6000 : 1500, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
        out.push_back({ "glu", GGML_TYPE_Q8_0, 3072, 1024, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
    }
    for (ggml_type t : { GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_Q8_0 }) { // weights with a scale per 16 values, 8-bit weights
        out.push_back({ "mv", t, 1280,  6100, 0, false, GGML_TYPE_COUNT, 0, 0, 0, 1000 });
        out.push_back({ "mv", t, 2048,  6144, 0, false, GGML_TYPE_COUNT, 0, 0, 0, 512  });
        out.push_back({ "mv", t, 18944, 1537, 0, false, GGML_TYPE_COUNT, 0, 0, 0, 897  });
    }
    for (int64_t n : { 1000, 1024 }) { // enough blocks for the two-group kernel (amp-mm2.cuh), odd and even numbers of superblocks
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K }) {
            out.push_back({ "mv", t, n == 1000 ? 1280 : 2048, n == 1000 ? 6100 : 6144, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
        }
    }
    for (int64_t n : { 2, 4, 8 }) { // long rows of IQ4_XS, blocks of 32 rows (GGML_CUDA_AMP_MT_IQ4): row counts that do not fill the last block, with and without a bias
        out.push_back({ "mv", GGML_TYPE_IQ4_XS, 18944, n == 4 ? 1537 : 1000, 0, n != 4, GGML_TYPE_COUNT, 0, 0, 0, n });
        out.push_back({ "mv", GGML_TYPE_IQ4_XS, 21504, 5376, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
    }
    const int heads[][2] = { { 4, 7 }, { 8, 3 }, { 8, 4 }, { 2, 8 }, { 1, 1 }, { 16, 1 }, { 32, 1 }, { 3, 5 } };
    int m = 0;
    for (int64_t n : { 1, 2, 3, 4, 8 }) { // few rows: gates and small projections
        for (int64_t rows : { 1, 48, 300 }) {
            out.push_back({ "mv", GGML_TYPE_Q8_0, rows == 300 ? 2048 : 5120, rows, 0, false, GGML_TYPE_COUNT, 0, 0, 0, n });
        }
    }
    for (int64_t D : { 64, 128 }) {
        for (int64_t cells : { 256, 1024, 7424, 20480 }) {
            for (const auto & h : heads) {
                out.push_back({ "attn", GGML_TYPE_F16, D, cells, 0, false, GGML_TYPE_COUNT, h[0], h[1], m++ % 4 });
            }
        }
    }
    for (int64_t S : { 2, 3, 4, 8 }) { // one query per stream
        for (int64_t cells : { 256, 4000, 7424 }) {
            for (const auto & h : heads) {
                if (h[1] > 1 && h[0]*h[1] % 4 == 0) {
                    const ggml_type t = m % 3 == 0 ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K;
                    out.push_back({ "attn", GGML_TYPE_F16, m % 2 ? 64 : 128, cells, 0, false, m % 4 == 3 ? GGML_TYPE_COUNT : t, h[0], h[1], m % 4, 1, S });
                    ++m;
                }
            }
        }
    }
    for (int64_t cells : { 256, 1024, 5000, 7424, 20480 }) { // the cache in Q8_0
        for (const auto & h : heads) {
            if (h[1] > 1) {
                const int64_t   S = cells == 5000 ? 1 + m % 4 : 1;
                const ggml_type t = h[0]*h[1] % 4 == 0 && m % 2 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT;
                out.push_back({ "attn", GGML_TYPE_Q8_0, 128, cells, 0, false, t, h[0], h[1], m % 4, 1, S });
                ++m;
            }
        }
    }
    { // decode on a quantized cache: a few tokens, so 1 to 100 query rows share a KV head; any number of cells
        const int shape[][2] = { { 4, 6 }, { 2, 8 }, { 8, 3 }, { 1, 7 }, { 4, 1 } };
        const int64_t tokens[] = { 1, 2, 3, 5, 8, 11 }, cells[] = { 40, 300, 1000, 5000, 5 };
        int i = 0;
        for (int64_t D : { 256, 128 }) {
            for (const auto & h : shape) {
                for (int64_t n : tokens) {
                    const ggml_type o = i % 5 == 4 && h[0]*h[1] % 4 == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT;
                    out.push_back({ "kvq", i % 4 == 3 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0, D, cells[i % 5], 0, false, o, h[0], h[1], (i/2) % 4, n, i % 7 == 6 ? 2 : 1 });
                    ++i;
                }
            }
        }
    }
    for (int64_t D : { 64, 128, 256 }) {
        for (int64_t cells : { 256, 1280, 8192 }) {
            for (int64_t n : { 96, 128, 333, 1024 }) {
                const auto & h = heads[m % 8];
                out.push_back({ "attn", GGML_TYPE_F16, D, cells, 0, false, GGML_TYPE_COUNT, h[0], h[1] > 1 ? h[1] : 2, m % 4, n });
                ++m;
            }
        }
    }
    { // attention, then its output projection: every order of the 8-bit rows, whole rows of keys and rows split by keys, one user and several
        const ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_XS, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1 };
        const int shape[][5] = { { 4, 7, 512, 1024, 1 }, { 8, 4, 1000, 5120, 1 }, { 4, 8, 96, 512, 1 }, { 2, 8, 128, 8192, 3 }, { 8, 1, 2048, 2048, 1 }, { 1, 4, 333, 256, 2 } };
        for (int64_t D : { 128, 256, 64 }) {
            for (int i = 0; i < (D == 64 ? 1 : 12); ++i) {
                const auto & s = shape[i % 6];
                out.push_back({ "attn", GGML_TYPE_F16, D, s[3], 0, i % 5 == 4, types[(i + (D == 256)) % 8], s[0], s[1], i % 4, s[2], s[4] });
            }
        }
    }
    for (int64_t D : { 64, 128, 256 }) { // attention sinks
        for (int64_t cells : { 256, 5120 }) {
            for (int64_t n : { 1, 1, 128, 333 }) {
                const auto & h = heads[m % 8];
                out.push_back({ "attn", GGML_TYPE_F16, D, cells, 0, true, GGML_TYPE_COUNT, h[0], h[1] > 1 ? h[1] : 2, m % 4, n });
                ++m;
            }
        }
    }
    for (int64_t cells : { 256, 5000 }) { // attention, then its output projection
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            for (const auto & h : heads) {
                if (h[0]*h[1] % 4 == 0) {
                    out.push_back({ "attn", GGML_TYPE_F16, h[0] == 8 ? 64 : 128, cells, 0, false, t, h[0], h[1], m++ % 4 });
                }
            }
        }
    }
    for (int64_t n : { 1, 2, 3, 4, 8 }) {
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            const bool big = n == 1 || n == 3 || n == 4;
            out.push_back({ "moe", t, big ? 2048 : 1024, big ? 768 : 512, 0, false, n == 1 && t == GGML_TYPE_Q4_K ? GGML_TYPE_Q6_K : t, big ? 128 : 64, 0, 0, n });
        }
        out.push_back({ "moe", GGML_TYPE_MXFP4, 2880, 1440, 0, true,  GGML_TYPE_COUNT, 16, 0, 0, n }); // biases on gate, up and down, softmax over the selected
        out.push_back({ "moe", GGML_TYPE_MXFP4, 1056, 992,  0, false, GGML_TYPE_COUNT, 64, 0, 0, n });
        out.push_back({ "moe", GGML_TYPE_MXFP4, 1056, 992,  0, true,  GGML_TYPE_COUNT, 32, 0, 0, n });
        out.push_back({ "moe", GGML_TYPE_Q4_K,  1024, 512,  0, true,  GGML_TYPE_COUNT, 64, 0, 0, n });
    }
    // prompts: about 8, 25, 64 and 128 tokens per expert; the down projection in the same type, in one with its own kernel, in one without
    const ggml_type prompt[][2] = { { GGML_TYPE_Q4_K, GGML_TYPE_Q4_K }, { GGML_TYPE_Q5_K, GGML_TYPE_Q5_K }, { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K }, { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K },
                                    { GGML_TYPE_Q6_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q6_K, GGML_TYPE_Q4_K } };
    for (int64_t n : { 64, 200, 512, 1024 }) {
        for (const auto & t : prompt) {
            out.push_back({ "moe", t[0], 1024, 512, 0, false, t[1], 64, 0, 0, n });
        }
    }
    for (int head : { 64, 128, 256 }) { // Q and K of a prompt: heads that fill a warp's share and heads that do not
        for (int rope : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE }) {
            for (int64_t n : { 16, 33, 512 }) {
                const int scaling = rope & GGML_ROPE_TYPE_MROPE ? 0 : m % 3;
                out.push_back({ "heads", GGML_TYPE_F16, 0, 0, rope, false, GGML_TYPE_COUNT, n == 33 ? 3 : 8, n == 33 ? 3 : 4, scaling, n, 1, head });
                ++m;
            }
        }
    }
    // SJ-KVaRN 4/4 cache of 128-wide head pairs, decode step: KV heads, query heads per KV head, tokens, records per head, cells behind them (rows), type of those
    const int sj[][5] = { { 4, 7, 1, 60, 300 }, { 8, 6, 1, 7, 1000 }, { 2, 8, 1, 0, 200 }, { 4, 2, 4, 25, 130 }, { 8, 4, 2, 180, 640 }, { 4, 1, 8, 3, 77 }, { 2, 1, 1, 1, 5 }, { 24, 3, 1, 12, 400 } };
    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        for (const auto & s : sj) {
            const ggml_type o = s[2] == 1 || s[2] == 4 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT; // an output product that reads the 8-bit activation
            out.push_back({ "sj", t, s[3], s[4], 0, false, o, s[0], s[1], m++ % 3, s[2] });
        }
        for (const auto & s : { std::array<int, 6>{ 4, 7, 1, 20, 300, 4 }, { 8, 4, 1, 3, 90, 2 }, { 4, 6, 1, 1, 700, 8 }, { 4, 2, 3, 9, 200, 3 }, { 8, 1, 2, 0, 130, 4 } }) {
            const ggml_type o = s[5] != 3 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT;
            out.push_back({ "sj", t, s[3], s[4], 0, false, o, s[0], s[1], m++ % 3, s[2], s[5] });
        }
        // prompts: KV heads, query heads per KV head, tokens, records per head, cells behind them, rope, bias
        for (const auto & s : { std::array<int, 7>{ 4, 7, 256, 5, 300, GGML_ROPE_TYPE_NEOX, 1 }, { 4, 6, 160, 5, 300, GGML_ROPE_TYPE_NORMAL, 0 }, { 8, 4, 300, 0, 400, GGML_ROPE_TYPE_NEOX, 0 },
                { 2, 3, 130, 3, 131, -1, 1 }, { 4, 1, 200, 2, 300, GGML_ROPE_TYPE_NORMAL, 1 }, { 6, 2, 128, 10, 200, -1, 0 } }) {
            out.push_back({ "sj", t, s[3], s[4], s[5], s[6] != 0, GGML_TYPE_COUNT, s[0], s[1], m++ % 3, s[2] });
            if (s[0]*s[1] % 2 == 0) { // with the output projection
                out.push_back({ "sj", t, s[3], s[4], s[5], s[6] != 0, m % 3 == 0 ? GGML_TYPE_Q8_0 : m % 3 == 1 ? GGML_TYPE_Q4_K : GGML_TYPE_IQ4_XS, s[0], s[1], m % 3, s[2] });
            }
        }
    }
    // experts of more rows
    for (const auto & t : { std::array<ggml_type, 2>{ GGML_TYPE_Q4_K, GGML_TYPE_Q4_K }, { GGML_TYPE_Q5_K, GGML_TYPE_Q5_K }, { GGML_TYPE_Q6_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K } }) {
        out.push_back({ "moe", t[0], 2048, 768, 0, false, t[1], 64, 0, 0, 1024 });
        out.push_back({ "moe", t[0], 1536, 1280, 0, false, t[1], 24, 0, 0, 700 });
    }
    // norms over the heads of Q and K ahead of the rotations of an SJ-KVaRN cache
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS }) {
        for (ggml_type s : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
            const bool neox = (t == GGML_TYPE_Q5_K) == (s == GGML_TYPE_Q8_0);
            out.push_back({ "layer", t, neox ? 4096 : 2048, 2816, neox ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL, neox, t == GGML_TYPE_Q4_K ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT, 0, 0, 0, 1, 1, 128, s });
        }
    }
    // prompts, gate and up weights in one launch: activation kinds 0 SwiGLU, 1 ReGLU, 2 GeGLU; the down weights want F16 scales with sums or F32 scales
    for (const auto & t : { std::array<ggml_type, 2>{ GGML_TYPE_Q4_K, GGML_TYPE_Q4_K }, { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q5_K, GGML_TYPE_Q5_K }, { GGML_TYPE_Q5_K, GGML_TYPE_Q8_0 },
            { GGML_TYPE_Q6_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q6_K, GGML_TYPE_Q4_K }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS } }) {
        out.push_back({ "mlp", t[0], 2048, 6144, 0, false, t[1], 0, 0, m % 3, 1024 });
        out.push_back({ "mlp", t[0], 1280, 4864, 0, false, t[1], 0, 0, m++ % 3 == 0 ? 0 : 1, 700 });
    }
    // prompts, K and V into an SJ-KVaRN cache: rows = KV heads, rope, bias, cols = tokens, head = with a norm of K, cache type
    for (ggml_type s : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        for (const auto & r : { std::array<int, 5>{ 4, GGML_ROPE_TYPE_NEOX, 1, 512, 0 }, { 8, GGML_ROPE_TYPE_NORMAL, 0, 300, 0 }, { 2, -1, 1, 131, 0 }, { 10, GGML_ROPE_TYPE_NEOX, 0, 200, 0 }, { 6, GGML_ROPE_TYPE_NEOX, 0, 257, 128 } }) {
            out.push_back({ "rows", s == GGML_TYPE_Q8_0 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K, 1024, r[0], r[1], r[2] != 0, GGML_TYPE_COUNT, 0, 0, 0, r[3], 1, r[4], s });
        }
    }
    // the attention of such a prompt with a norm of Q
    for (ggml_type s : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        out.push_back({ "sj", s, 5, 300, GGML_ROPE_TYPE_NEOX, false, GGML_TYPE_COUNT, 4, 8, 0, 256, 1, 128 });
        out.push_back({ "sj", s, 2, 200, GGML_ROPE_TYPE_NORMAL, true, GGML_TYPE_Q4_K, 8, 4, 0, 160, 1, 128 });
    }
    // prompts, the norm ahead of a feed-forward net: its three readers want the same 8-bit rows
    for (const auto & t : { std::array<ggml_type, 2>{ GGML_TYPE_Q4_K, GGML_TYPE_Q4_K }, { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS } }) {
        out.push_back({ "mlp", t[0], 2048, 5120, 0, true, t[1], 0, 0, 0, 1024 });
        out.push_back({ "mlp", t[0], 1280, 3584, 0, true, t[1], 0, 0, 0, 300 });
    }
    // SJ-KVaRN 4/4 cache of 256-wide heads, decode step: KV heads, query heads per KV head, records per head, cells behind them, output product, users
    for (ggml_type t : { GGML_TYPE_Q8_0 }) {
        for (const auto & s : { std::array<int, 6>{ 4, 6, 60, 300, 1, 1 }, { 2, 8, 7, 1000, 0, 1 }, { 4, 4, 0, 200, 1, 1 }, { 1, 1, 1, 5, 0, 1 }, { 16, 2, 25, 640, 1, 1 }, { 6, 5, 180, 77, 0, 1 }, { 2, 6, 200, 1500, 1, 1 }, { 1, 8, 90, 900, 0, 1 }, { 3, 7, 40, 30, 1, 3 },
                { 4, 6, 12, 500, 1, 4 }, { 2, 8, 3, 90, 0, 2 }, { 4, 6, 1, 300, 1, 8 } }) {
            out.push_back({ "sjw", t, s[2], s[3], 0, false, s[4] ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[0], s[1], m++ % 3, 1, s[5] });
        }
    }
    // the end of a delta-net layer (norm over heads of 128, gate) or of an attention with a gate, and the output projection: type of its weights, type of the
    // gate's weights, 0 = norm and silu, 1 = norm and sigmoid, 2 = sigmoid alone, tokens, sequences
    for (const auto & t : { std::array<ggml_type, 2>{ GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K },
            { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 } }) {
        for (const auto & a : { std::array<int, 3>{ 0, 1, 1 }, { 0, 1, 4 }, { 0, 3, 1 }, { 1, 1, 1 }, { 1, 8, 1 }, { 2, 1, 1 }, { 2, 4, 1 }, { 0, 512, 1 } }) {
            out.push_back({ "gated", t[0], 6144, 1280, 0, false, t[1], 0, 0, a[0], a[1], a[2] });
        }
    }
    // a layer whose output gets a norm, the residual, at times a factor (mask), and the norm and first product of the next one: K, rows of x
    for (const auto & t : { std::array<int, 4>{ GGML_TYPE_IQ4_XS, 5376, 1, 1 }, { GGML_TYPE_IQ4_XS, 5376, 1, 0 }, { GGML_TYPE_IQ4_XS, 5376, 4, 1 }, { GGML_TYPE_IQ4_XS, 5376, 3, 0 }, { GGML_TYPE_Q4_K, 3584, 1, 0 }, { GGML_TYPE_Q4_K, 5120, 3, 0 }, { GGML_TYPE_Q4_K, 5120, 8, 1 }, { GGML_TYPE_Q6_K, 2304, 1, 1 }, { GGML_TYPE_Q5_K, 1024, 1, 0 },
            { GGML_TYPE_Q4_0, 3840, 1, 1 }, { GGML_TYPE_Q8_0, 2560, 1, 0 }, { GGML_TYPE_Q5_K, 8192, 2, 0 }, { GGML_TYPE_IQ4_NL, 6144, 1, 0 }, { GGML_TYPE_Q6_K, 4096, 1, 0 } }) {
        out.push_back({ "post", (ggml_type) t[0], t[1], t[1], 0, false, GGML_TYPE_COUNT, 0, 0, t[3], t[2] });
    }
    // keys and values into an SJ-KVaRN cache of 256-wide heads: heads, rotation, bias, tokens, norm, values rotated by position
    for (ggml_type s : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        for (const auto & r : { std::array<int, 6>{ 4, GGML_ROPE_TYPE_IMROPE, 0, 1, 1, 64 }, { 4, GGML_ROPE_TYPE_IMROPE, 0, 4, 1, 64 }, { 4, GGML_ROPE_TYPE_IMROPE, 0, 600, 1, 64 }, { 2, GGML_ROPE_TYPE_NEOX, 1, 1, 1, 256 }, { 2, GGML_ROPE_TYPE_NEOX, 0, 8, 1, 128 },
                { 5, GGML_ROPE_TYPE_NORMAL, 0, 1, 0, 256 }, { 16, GGML_ROPE_TYPE_NEOX, 0, 300, 1, 256 }, { 3, -1, 1, 1, 0, 0 }, { 2, GGML_ROPE_TYPE_MROPE, 0, 33, 1, 32 }, { 6, GGML_ROPE_TYPE_NORMAL, 0, 140, 1, 256 } }) {
            out.push_back({ "rows", s == GGML_TYPE_Q8_0 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K, 1024, r[0], r[1], r[2] != 0, GGML_TYPE_COUNT, 256, r[5], 0, r[3], 1, r[4] ? 256 : 0, s });
        }
    }
    // the same with a norm over the values as well
    for (int64_t T : { 1, 5, 200 }) {
        out.push_back({ "rows", GGML_TYPE_IQ4_XS, 1024, 16, T == 5 ? GGML_ROPE_TYPE_NORMAL : GGML_ROPE_TYPE_NEOX, false, GGML_TYPE_COUNT, 256, 256, 1, T, 1, 256, T == 200 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0 });
    }
    // decode steps on an SJ-KVaRN 4/4 cache of 512-wide heads: KV heads, query heads per KV head, records per head, cells behind them, output product, tokens, users
    for (const auto & s : { std::array<int, 7>{ 4, 8, 60, 300, 1, 1, 1 }, { 4, 8, 0, 200, 0, 1, 1 }, { 1, 4, 7, 1000, 1, 1, 1 }, { 2, 6, 150, 1500, 0, 1, 1 }, { 1, 1, 1, 5, 0, 1, 1 }, { 4, 8, 25, 640, 0, 2, 1 },
            { 4, 8, 90, 900, 0, 4, 1 }, { 2, 3, 12, 77, 0, 7, 1 }, { 4, 8, 12, 500, 1, 1, 3 } }) {
        out.push_back({ "sjw", GGML_TYPE_Q8_0, s[2], s[3], 0, false, s[4] ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[0], s[1], m++ % 3, s[5], s[6], 512 });
    }
    // several tokens of one user on such caches: the same, head width instead of users
    for (const auto & s : { std::array<int, 7>{ 4, 6, 60, 300, 1, 4, 256 }, { 2, 8, 25, 640, 0, 6, 256 }, { 4, 6, 90, 900, 1, 8, 256 }, { 1, 8, 12, 77, 0, 3, 256 }, { 16, 2, 7, 300, 0, 7, 256 }, { 4, 4, 0, 200, 1, 5, 256 },
            { 4, 8, 60, 300, 1, 2, 512 }, { 4, 8, 25, 640, 0, 3, 512 }, { 1, 4, 90, 900, 1, 5, 512 }, { 2, 6, 12, 77, 0, 6, 512 }, { 4, 8, 180, 1500, 1, 8, 512 }, { 4, 8, 0, 200, 0, 8, 512 }, { 4, 6, 240, 640, 0, 4, 256 }, { 4, 8, 12, 500, 1, 7, 512 } }) {
        out.push_back({ "sjw", GGML_TYPE_Q8_0, s[2], s[3], 0, false, s[4] ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[0], s[1], m++ % 3, s[5], 1, s[6] == 512 ? 512 : 0 });
    }
    // and with pairs of 128-wide heads, 9 to 128 query rows per KV head
    for (const auto & s : { std::array<int, 6>{ 4, 7, 4, 60, 300, 1 }, { 4, 7, 2, 180, 900, 1 }, { 2, 16, 8, 60, 400, 0 }, { 2, 16, 3, 7, 77, 1 }, { 4, 8, 5, 25, 640, 0 }, { 8, 4, 6, 12, 130, 1 }, { 2, 12, 8, 0, 200, 1 },
            { 4, 7, 7, 90, 1500, 0 }, { 24, 3, 5, 3, 300, 1 } }) {
        out.push_back({ "sj", GGML_TYPE_Q8_0, s[3], s[4], 0, false, s[5] ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[0], s[1], m++ % 3, s[2] });
    }
    // K and V of a few tokens into an SJ-KVaRN cache, both in one launch: rows = KV heads, rope, bias, cols = tokens, head = with a norm of K, cache type
    for (ggml_type s : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        for (const auto & r : { std::array<int, 5>{ 2, GGML_ROPE_TYPE_NEOX, 0, 8, 128 }, { 4, GGML_ROPE_TYPE_NEOX, 1, 4, 0 }, { 4, GGML_ROPE_TYPE_NEOX, 0, 2, 128 }, { 10, GGML_ROPE_TYPE_NORMAL, 0, 33, 0 },
                { 8, -1, 1, 127, 0 }, { 2, GGML_ROPE_TYPE_NORMAL, 1, 3, 128 } }) {
            out.push_back({ "rows", s == GGML_TYPE_Q8_0 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K, 1024, r[0], r[1], r[2] != 0, GGML_TYPE_COUNT, 0, 0, 0, r[3], 1, r[4], s });
        }
    }
    // prompts of 9 to 127 tokens, F16 cells: head size, KV heads, query heads per KV head, tokens, cells, output product, streams
    for (const auto & s : { std::array<int, 7>{ 128, 4, 7, 60, 8192, 1, 1 }, { 128, 4, 8, 17, 3072, 0, 1 }, { 128, 4, 8, 32, 20480, 1, 1 }, { 128, 2, 16, 9, 1024, 0, 1 }, { 128, 1, 4, 16, 512, 0, 1 }, { 128, 2, 3, 33, 2048, 1, 1 },
            { 128, 4, 8, 90, 4096, 0, 1 }, { 64, 4, 8, 64, 4096, 1, 1 }, { 64, 3, 5, 25, 1280, 0, 1 }, { 256, 4, 6, 48, 4096, 1, 1 }, { 256, 2, 8, 20, 1536, 0, 1 }, { 256, 1, 2, 60, 768, 1, 1 }, { 128, 4, 7, 40, 2048, 0, 2 }, { 128, 4, 8, 95, 1024, 1, 1 } }) {
        out.push_back({ "attn", GGML_TYPE_F16, s[0], s[4], 0, m % 5 == 0, s[5] ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[1], s[2], m % 4, s[3], s[6] });
        ++m;
    }
    // the same on an SJ-KVaRN 4/4 cache of paired 128-wide heads: KV heads, query heads per KV head, tokens, records per head, cells behind them, rotation, bias, output product, norm
    for (const auto & s : { std::array<int, 9>{ 4, 7, 60, 60, 300, 0, 0, 1, 0 }, { 4, 8, 33, 25, 640, 0, 0, 0, 0 }, { 4, 8, 20, 180, 900, 0, 0, 1, 0 }, { 2, 16, 17, 7, 77, 0, 0, 0, 0 }, { 2, 16, 90, 60, 400, 0, 0, 1, 0 },
            { 4, 7, 127, 12, 130, 0, 0, 0, 0 }, { 8, 4, 40, 0, 300, 0, 0, 1, 0 }, { 4, 7, 50, 20, 200, GGML_ROPE_TYPE_NEOX, 1, 1, 0 }, { 4, 8, 64, 5, 300, GGML_ROPE_TYPE_NEOX, 0, 0, 128 }, { 8, 4, 100, 3, 200, GGML_ROPE_TYPE_NEOX, 1, 1, 128 } }) {
        for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
            out.push_back({ "sj", t, s[3], s[4], s[5], s[6] != 0, s[7] ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[0], s[1], m++ % 3, s[2], 1, s[8] });
        }
    }
    // prompts on IQ4_XS and IQ4_NL weights: rows that begin at 8 (mod 16) for an odd number of blocks, rows and columns that do not fill the last tile
    for (ggml_type t : { GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL }) {
        out.push_back({ "mv", t, 1280, 5376, 0, false, GGML_TYPE_COUNT, 0, 0, 0, 1024 });
        out.push_back({ "mv", t, 1024, 5441, 0, false, GGML_TYPE_COUNT, 0, 0, 0, 1100 });
        out.push_back({ "mv", t, 256, 2816, 0, false, GGML_TYPE_COUNT, 0, 0, 0, 2048 });
        out.push_back({ "mlp", t, 1280, 6144, 0, false, t, 0, 0, 2, 1024 });
        out.push_back({ "mlp", t, 2048, 4864, 0, true, t == GGML_TYPE_IQ4_XS ? GGML_TYPE_Q4_K : GGML_TYPE_Q8_0, 0, 0, 0, 700 });
    }
    // K and V of one token per stream: the cache of all streams as one matrix stands between the two writes
    for (int hkv : { 0, 256 }) {
        out.push_back({ "rows", GGML_TYPE_Q4_K, 1024, 4, GGML_ROPE_TYPE_NEOX, false, GGML_TYPE_COUNT, hkv, hkv ? 256 : 0, 0, 4, 4, 128, GGML_TYPE_Q8_0 });
        out.push_back({ "rows", GGML_TYPE_Q6_K, 1024, 2, GGML_ROPE_TYPE_NORMAL, false, GGML_TYPE_COUNT, hkv, hkv ? 256 : 0, 0, 2, 2, 0, GGML_TYPE_F16 });
    }
    // Q, K and V of 2 to 8 rows in one launch: one type, V in Q6_K, K and V with more rows than Q, rows that do not fill the last block
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS }) {
        for (int64_t cols : { 2, 4, 7, 8 }) {
            out.push_back({ "qkv", t, 2048, 4096, 0, false, GGML_TYPE_COUNT, 512, 0, 0, cols });
            out.push_back({ "qkv", t, cols == 4 ? 12288 : 768, 1000, 0, true, t == GGML_TYPE_Q6_K ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K, 1541, 0, 0, cols });
        }
    }
    // attention with large logits: the largest one of the first cells a row sees may lie far below or above zero. Head size, KV heads, query heads per KV head, tokens
    for (const auto & s : { std::array<int, 4>{ 128, 4, 7, 8 }, { 128, 2, 16, 8 }, { 128, 4, 7, 2 }, { 128, 4, 8, 5 }, { 128, 8, 4, 6 }, { 128, 4, 7, 1 }, { 128, 4, 2, 4 }, { 128, 4, 7, 60 }, { 128, 4, 8, 256 }, { 256, 4, 6, 1 }, { 256, 4, 6, 4 },
            { 256, 2, 8, 8 }, { 512, 4, 8, 1 }, { 512, 4, 8, 4 } }) {
        for (int loud : { 1, 2 }) {
            const int64_t n = loud == 1 ? 300 : m % 2 ? s[3] : s[3] + 30;
            if (s[0] == 128) {
                out.push_back({ "sj", GGML_TYPE_Q8_0, loud == 1 ? 20 : 0, n, 0, false, GGML_TYPE_COUNT, s[1], s[2], (int) (m++ % 2), s[3], 1, 0, GGML_TYPE_COUNT, loud });
            } else {
                out.push_back({ "sjw", GGML_TYPE_Q8_0, loud == 1 ? 20 : 0, n, 0, false, GGML_TYPE_COUNT, s[1], s[2], (int) (m++ % 2), s[3], 1, s[0] == 512 ? 512 : 0, GGML_TYPE_COUNT, loud });
            }
        }
    }
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (const auto & s : { std::array<int, 4>{ 128, 4, 7, 1 }, { 64, 4, 8, 1 }, { 256, 4, 6, 1 }, { 128, 2, 16, 8 }, { 128, 4, 7, 3 }, { 256, 4, 6, 5 }, { 128, 4, 7, 40 }, { 128, 4, 7, 300 }, { 256, 2, 8, 200 } }) {
            for (int loud : { 1, 2 }) {
                out.push_back({ "attn", t, s[0], 4096, 0, false, GGML_TYPE_COUNT, s[1], s[2], 0, s[3], 1, 0, GGML_TYPE_COUNT, loud });
            }
        }
        out.push_back({ "attn", t, 128, 2048, 0, false, GGML_TYPE_COUNT, 4, 7, 0, 1, 4, 0, GGML_TYPE_COUNT, 1 });
        out.push_back({ "attn", t, 128, 2048, 0, false, GGML_TYPE_COUNT, 4, 7, 0, 20, 2, 0, GGML_TYPE_COUNT, 1 });
    }
    for (int loud : { 1, 2 }) { // several users
        out.push_back({ "sj",  GGML_TYPE_Q8_0, loud == 1 ? 12 : 0, 200, 0, false, GGML_TYPE_COUNT, 4, 7, 0, 1, 4, 0,   GGML_TYPE_COUNT, loud });
        out.push_back({ "sjw", GGML_TYPE_Q8_0, loud == 1 ? 12 : 0, 200, 0, false, GGML_TYPE_COUNT, 4, 6, 0, 1, 4, 0,   GGML_TYPE_COUNT, loud });
        out.push_back({ "sjw", GGML_TYPE_Q8_0, loud == 1 ? 12 : 0, 200, 0, false, GGML_TYPE_COUNT, 4, 8, 0, 1, 3, 512, GGML_TYPE_COUNT, loud });
    }
    // prompts of up to 512 tokens whose heads follow each other in the tiles, a head may begin in the middle of one: KV heads, query heads per KV head, tokens, records per head, cells behind them
    for (const auto & s : { std::array<int, 5>{ 4, 7, 38, 60, 300 }, { 4, 8, 72, 25, 640 }, { 2, 16, 21, 7, 200 }, { 4, 8, 104, 12, 400 }, { 4, 7, 140, 60, 300 }, { 4, 8, 200, 25, 640 }, { 2, 16, 330, 90, 700 }, { 8, 4, 400, 12, 900 }, { 2, 3, 500, 30, 900 } }) {
        for (int loud : { 0, 1, 2 }) {
            const int cells = loud == 2 ? s[2] + 30 : std::max(s[4], s[2] + 60);
            out.push_back({ "sj", m % 2 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16, loud == 2 ? 0 : s[3], cells, 0, false, m % 4 == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[0], s[1], (int) (loud ? m % 2 : m % 3), s[2], 1, 0, GGML_TYPE_COUNT, loud });
            ++m;
        }
    }
    for (const auto & s : { std::array<int, 6>{ 128, 4, 7, 38, 4096, 1 }, { 128, 4, 8, 140, 8192, 1 }, { 128, 2, 16, 330, 2048, 1 }, { 64, 4, 8, 300, 4096, 1 }, { 256, 2, 8, 150, 1536, 1 }, { 128, 4, 7, 72, 2048, 2 }, { 128, 1, 4, 500, 1024, 1 }, { 64, 3, 5, 77, 1280, 1 } }) {
        for (int loud : { 0, 1, 2 }) {
            if (loud == 0 || s[5] == 1) {
                out.push_back({ "attn", GGML_TYPE_F16, s[0], s[4], 0, false, GGML_TYPE_COUNT, s[1], s[2], (int) (loud ? 0 : m % 4), s[3], s[5], 0, GGML_TYPE_COUNT, loud });
                ++m;
            }
        }
    }
    // SJ-KVaRN caches as a server leaves them, 4,100 to 4,864 cells behind the records: blocks and warps end the records and go on with the rows. Head size, KV heads, query heads per KV head,
    // tokens, records per head, cells behind them, users
    for (const auto & s : { std::array<int, 7>{ 128, 8, 4, 1, 30, 4100, 1 }, { 128, 4, 7, 1, 61, 4488, 1 }, { 128, 2, 16, 1, 12, 4864, 1 }, { 128, 8, 4, 1, 0, 4300, 1 }, { 128, 4, 2, 1, 5, 4721, 1 }, { 128, 4, 8, 1, 20, 4224, 4 },
            { 128, 8, 4, 5, 30, 4224, 1 }, { 128, 8, 4, 7, 17, 4544, 1 }, { 128, 8, 4, 12, 33, 4224, 1 }, { 128, 8, 4, 21, 24, 4864, 1 }, { 128, 8, 4, 32, 9, 4100, 1 }, { 128, 4, 7, 7, 40, 4361, 1 }, { 128, 4, 7, 16, 21, 4700, 1 },
            { 128, 2, 16, 8, 50, 4232, 1 }, { 128, 2, 16, 4, 3, 4800, 1 }, { 256, 4, 6, 1, 30, 4224, 1 }, { 256, 2, 8, 1, 7, 4864, 1 }, { 256, 4, 6, 4, 25, 4488, 1 }, { 256, 4, 6, 1, 12, 4300, 3 }, { 512, 4, 8, 1, 14, 4224, 1 },
            { 512, 4, 8, 4, 10, 4864, 1 } }) {
        for (int loud : { 0, 1 }) {
            out.push_back({ s[0] == 128 ? "sj" : "sjw", GGML_TYPE_Q8_0, s[4], s[5], 0, false, m % 3 == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[1], s[2], (int) (m % 3), s[3], s[6], s[0] == 512 ? 512 : 0, GGML_TYPE_COUNT, loud });
            ++m;
        }
    }
    // mat-muls of 9 to 32 rows: the last group of columns full or not, weight rows that do not fill the last block, K with an odd number of superblocks
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
        for (int64_t cols : { 9, 16, 17, 21, 24, 25, 31, 32 }) {
            out.push_back({ "mv", t, cols % 2 ? 1280 : 4096, 1000, 0, cols % 3 == 0, GGML_TYPE_COUNT, 0, 0, 0, cols });
            out.push_back({ "mv", t, cols == 21 ? 18944 : 256, 512, 0, false, GGML_TYPE_COUNT, 0, 0, 0, cols });
        }
        out.push_back({ "mlp", t, 2048, 5120, 0, true,  t, 0, 0, 0, 21 });
        out.push_back({ "mlp", t, 1280, 3584, 0, false, t, 0, 0, 1, 30 });
        for (int64_t cols : { 9, 24, 32 }) { // Q, K and V in one launch
            out.push_back({ "qkv", t, 2048, 4096, 0, false, GGML_TYPE_COUNT, 512, 0, 0, cols });
            out.push_back({ "qkv", t, 768, 1000, 0, true, t == GGML_TYPE_Q6_K ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K, 1541, 0, 0, cols });
        }
    }
    // mat-muls of 33 and more rows, from 65 on as several groups of columns (GGML_CUDA_AMP_MTN=15)
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
        for (int64_t cols : { 33, 40, 48, 49, 63, 64, 65, 100, 128, 200 }) {
            out.push_back({ "mv", t, cols % 2 ? 1280 : 4096, 1000, 0, cols % 3 == 0, GGML_TYPE_COUNT, 0, 0, 0, cols });
        }
        out.push_back({ "mlp", t, 2048, 5120, 0, true, t, 0, 0, 0, 45 });
        out.push_back({ "mlp", t, 2048, 5120, 0, true, t, 0, 0, 0, 130 });
        out.push_back({ "qkv", t, 768, 1000, 0, true, GGML_TYPE_COUNT, 1541, 0, 0, 38 });
        out.push_back({ "qkv", t, 2048, 4096, 0, false, GGML_TYPE_COUNT, 512, 0, 0, 150 });
    }
    // queries on their way to the attention in the launch of keys and values
    for (ggml_type s : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        for (const auto & r : std::initializer_list<std::array<int, 5>>{ { 8, GGML_ROPE_TYPE_NORMAL, 0, 5, 128 }, { 4, GGML_ROPE_TYPE_NEOX, 1, 17, 0 }, { 16, GGML_ROPE_TYPE_NEOX, 0, 2, 128 }, { 8, GGML_ROPE_TYPE_NORMAL, 0, 100, 0 } }) {
            out.push_back({ "rows", GGML_TYPE_Q4_K, 1024, r[0], r[1], r[2] != 0, GGML_TYPE_COUNT, 0, 0, 3, r[3], 1, r[4], s });
        }
    }
    // the sum with the residual in the launch of the norm behind it, 1 to 8 rows, and 9 to 15 rows on the prompt's norm
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_XS }) {
        for (int64_t cols : { 1, 3, 8, 12 }) {
            out.push_back({ "mlp", t, cols == 3 ? 5120 : 2048, 3584, 0, true, t, 0, 0, 0, cols });
        }
    }
    // prompts of 24 to 127 tokens on an SJ-KVaRN 4/4 cache of 256-wide heads (GGML_CUDA_AMP_SJP_FEW): KV heads, query heads per KV head, tokens, records per head, cells behind them, output product, logits
    for (const auto & s : { std::array<int, 7>{ 4, 6, 24, 30, 300, 1, 0 }, { 4, 6, 40, 60, 640, 0, 0 }, { 4, 6, 62, 45, 4224, 1, 0 }, { 4, 6, 90, 20, 900, 0, 0 }, { 4, 6, 109, 12, 130, 1, 0 }, { 4, 6, 127, 7, 77, 0, 0 },
            { 2, 8, 33, 25, 300, 1, 0 }, { 2, 8, 70, 3, 1100, 0, 0 }, { 16, 2, 66, 9, 500, 1, 0 }, { 1, 4, 100, 40, 260, 0, 0 }, { 4, 6, 62, 45, 300, 0, 1 }, { 4, 6, 100, 45, 300, 0, 1 }, { 2, 8, 40, 0, 4100, 0, 2 } }) {
        for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
            out.push_back({ "sjw", t, s[3], s[4], 0, false, s[5] ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[0], s[1], s[6] ? 0 : (int) (m % 3), s[2], 1, 0, GGML_TYPE_COUNT, s[6] });
            ++m;
        }
    }
    // records of which the card holds a part (GGML_CUDA_AMP_SJ_TIER): first run, all strips read in host memory; later ones, those that found room on the card. Head size,
    // KV heads, query heads per KV head, tokens, records per head, cells behind them, users, room in percent and runs
    for (const auto & s : { std::array<int, 8>{ 128, 4, 8, 1, 30, 300, 1, 1001 }, { 128, 4, 8, 1, 30, 300, 1, 1003 }, { 128, 4, 8, 1, 61, 4224, 1, 404 }, { 128, 4, 8, 1, 20, 4224, 4, 1003 }, { 128, 4, 8, 1, 20, 700, 4, 303 },
            { 128, 4, 8, 2, 33, 500, 1, 1003 }, { 128, 4, 8, 8, 25, 4224, 1, 505 }, { 128, 8, 4, 5, 30, 4224, 1, 1001 }, { 128, 4, 7, 1, 45, 640, 1, 703 }, { 128, 2, 16, 4, 9, 900, 1, 1004 }, { 256, 4, 6, 1, 30, 4224, 1, 1003 },
            { 256, 4, 6, 1, 45, 300, 1, 304 }, { 256, 4, 6, 4, 25, 4488, 1, 603 }, { 256, 2, 8, 8, 40, 300, 1, 1001 }, { 256, 4, 6, 1, 12, 4300, 3, 1003 } }) {
        for (int loud : { 0, 1 }) {
            out.push_back({ s[0] == 128 ? "sj" : "sjw", GGML_TYPE_Q8_0, s[4], s[5], 0, false, m % 3 == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[1], s[2], (int) (m % 3), s[3], s[6], 0, GGML_TYPE_COUNT, loud, s[7] });
            ++m;
        }
    }
    // several users with 9 to 128 query rows per KV head each (GGML_CUDA_AMP_SJ_MANY_USERS): KV heads, query heads per KV head, tokens, records per head, cells behind them, users, room for the records
    for (const auto & s : { std::array<int, 7>{ 2, 16, 1, 30, 300, 4, 0 }, { 2, 16, 1, 12, 4864, 4, 0 }, { 2, 16, 1, 61, 4488, 2, 0 }, { 2, 16, 1, 0, 4300, 3, 0 }, { 2, 16, 2, 7, 200, 8, 0 }, { 4, 7, 4, 20, 700, 2, 0 },
            { 4, 7, 2, 40, 4361, 4, 0 }, { 8, 4, 5, 9, 4100, 3, 0 }, { 4, 8, 3, 25, 640, 4, 0 }, { 2, 16, 1, 20, 4224, 4, 1003 }, { 4, 7, 3, 30, 300, 2, 303 },
            { 2, 16, 3, 15, 4300, 4, 0 }, { 2, 16, 4, 33, 600, 3, 0 }, { 2, 16, 5, 8, 4224, 2, 0 }, { 2, 16, 8, 21, 900, 4, 0 }, { 4, 8, 7, 12, 4100, 4, 0 }, { 2, 16, 6, 25, 400, 3, 603 } }) {
        for (int loud : { 0, 1, 2 }) {
            if (loud == 2 && (s[6] != 0 || s[2] > 2)) {
                continue; // no records
            }
            out.push_back({ "sj", GGML_TYPE_Q8_0, loud == 2 ? 0 : s[3], s[4], 0, false, m % 3 == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[0], s[1], (int) (m % 3), s[2], s[5], 0, GGML_TYPE_COUNT, loud, s[6] });
            ++m;
        }
    }
    // one token on plain caches with 10 to 16 query heads per KV head (GGML_CUDA_AMP_ATTN_ROWS): KV heads, query heads per KV head, cells, users, a logit for a value of zero
    for (const auto & s : { std::array<int, 5>{ 2, 16, 4096, 1, 0 }, { 2, 16, 4096, 4, 0 }, { 2, 16, 2304, 3, 1 }, { 1, 12, 1024, 1, 0 }, { 4, 10, 8192, 2, 0 }, { 3, 14, 256, 1, 1 }, { 2, 16, 32768, 1, 0 } }) {
        for (int k = 0; k < 4; ++k) { // F16, Q8_0, F16 with loud logits, F16 in heads of 64
            out.push_back({ "attn", k == 1 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16, k == 3 ? 64 : 128, s[2], 0, s[4] != 0, m % 2 && s[0]*s[1] % 4 == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[0], s[1], k == 2 ? 0 : (int) (m % 4), 1, s[3], 0, GGML_TYPE_COUNT, k == 2 ? 1 : 0 });
            ++m;
        }
    }
    // weights in blocks of 32 values, rows of any number of them (GGML_CUDA_AMP_N32), and gate and up in one matrix (GGML_CUDA_AMP_HALVES)
    for (const ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1 }) {
        for (const auto & s : { std::array<int, 2>{ 2112, 2816 }, { 2560, 10240 }, { 704, 1000 }, { 1056, 333 }, { 9248, 2049 } }) {
            out.push_back({ "mv", t, s[0], s[1], 0, m++ % 2 == 0 });
        }
        out.push_back({ "glu", t, 2848, 2112, 0, false });
        out.push_back({ "glu", t, 2560, 4096, 0, false });
        out.push_back({ "layer", t, 2816, 2112, GGML_ROPE_TYPE_NEOX, false });
        for (const int n : { 1, 3, 8 }) {
            out.push_back({ "moe", t, 2848, 736, 0, false, GGML_TYPE_COUNT, 32, 0, 0, n });
            out.push_back({ "moe", GGML_TYPE_Q4_K, 2816, 704, 0, false, t, 64, 0, n == 3 ? 2 : 1, n });
        }
    }
    for (const int n : { 1, 4 }) {
        out.push_back({ "moe", GGML_TYPE_Q4_0, 2816, 704, 0, false, GGML_TYPE_COUNT, 64, 0, 1, n });
        out.push_back({ "moe", GGML_TYPE_Q8_0, 2848, 736, 0, false, GGML_TYPE_COUNT, 32, 0, 1, n });
        out.push_back({ "moe", GGML_TYPE_Q6_K, 2560, 736, 0, false, GGML_TYPE_Q8_0, 32, 0, 2, n });
    }
    for (const ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        out.push_back({ "glu", t, 4096, 7000, 0, false, GGML_TYPE_COUNT, 0, 0, 1 });
        out.push_back({ "glu", t, 2560, 512, 0, false, GGML_TYPE_COUNT, 0, 0, 2 });
    }
    // the same for prompts of experts (bit 2 of both): a width of 5.5 steps, tiles that end in the middle of a chunk, fewer columns than the 8-bit tiles take
    for (const ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0 }) {
        out.push_back({ "moe", GGML_TYPE_Q4_K, 2816, 704, 0, false, t, 64, 0, 1, 1024 });
        out.push_back({ "moe", t, 2848, 736, 0, false, GGML_TYPE_COUNT, 32, 0, 0, 700 });
        out.push_back({ "moe", t, 2560, 768, 0, false, GGML_TYPE_COUNT, 24, 0, 2, 513 });
    }
    out.push_back({ "moe", GGML_TYPE_Q4_K, 2816, 704, 0, false, GGML_TYPE_Q5_1, 64, 0, 1, 300 });
    out.push_back({ "moe", GGML_TYPE_Q5_K, 1536, 1280, 0, false, GGML_TYPE_COUNT, 24, 0, 2, 700 });
    out.push_back({ "moe", GGML_TYPE_Q6_K, 1536, 1280, 0, false, GGML_TYPE_COUNT, 24, 0, 1, 700 });
    out.push_back({ "moe", GGML_TYPE_Q4_0, 2816, 704, 0, false, GGML_TYPE_COUNT, 64, 0, 1, 2048 });
    // Q4_0 weights times 9 to 255 rows in the kernel for few rows (GGML_CUDA_AMP_MTN with 16, from 33 rows on with 4 too)
    for (int64_t cols : { 9, 16, 24, 25, 32, 33, 48, 63, 64, 65, 128, 200 }) {
        out.push_back({ "mv", GGML_TYPE_Q4_0, cols % 2 ? 1280 : 3840, cols % 3 ? 1000 : 4096, 0, cols % 3 == 0, GGML_TYPE_COUNT, 0, 0, 0, cols });
    }
    out.push_back({ "mlp", GGML_TYPE_Q4_0, 2048, 5120, 0, true, GGML_TYPE_Q4_0, 0, 0, 0, 20 });
    out.push_back({ "mlp", GGML_TYPE_Q4_0, 2048, 5120, 0, true, GGML_TYPE_Q4_0, 0, 0, 0, 45 });
    out.push_back({ "mlp", GGML_TYPE_Q4_0, 3840, 15360, 0, false, GGML_TYPE_Q4_0, 0, 0, 0, 130 });
    out.push_back({ "qkv", GGML_TYPE_Q4_0, 2048, 4096, 0, false, GGML_TYPE_COUNT, 512, 0, 0, 12 });
    out.push_back({ "qkv", GGML_TYPE_Q4_0, 768, 1000, 0, true, GGML_TYPE_COUNT, 1541, 0, 0, 38 });
    out.push_back({ "qkv", GGML_TYPE_Q4_0, 2048, 4096, 0, false, GGML_TYPE_COUNT, 512, 0, 0, 150 });
    out.push_back({ "qkv", GGML_TYPE_Q4_0, 768, 1000, 0, true, GGML_TYPE_Q4_K, 1541, 0, 0, 24 });
    // IQ4_XS weights times 9 to 32 rows in the kernel for few rows (GGML_CUDA_AMP_MTN with 32), an odd number of superblocks too: rows that begin at 8 mod 16
    for (int64_t cols : { 9, 12, 16, 17, 20, 24, 25, 32 }) {
        out.push_back({ "mv", GGML_TYPE_IQ4_XS, cols % 2 ? 1280 : 5376, cols % 3 ? 4100 : 21504, 0, cols % 3 == 0, GGML_TYPE_COUNT, 0, 0, 0, cols });
    }
    out.push_back({ "mlp", GGML_TYPE_IQ4_XS, 2048, 5120, 0, true,  GGML_TYPE_IQ4_XS, 0, 0, 0, 12 });
    out.push_back({ "mlp", GGML_TYPE_IQ4_XS, 5376, 21504, 0, false, GGML_TYPE_IQ4_XS, 0, 0, 0, 20 });
    out.push_back({ "qkv", GGML_TYPE_IQ4_XS, 2048, 4096, 0, false, GGML_TYPE_COUNT, 2048, 0, 0, 12 });
    out.push_back({ "qkv", GGML_TYPE_IQ4_XS, 2304, 4096, 0, true,  GGML_TYPE_COUNT, 2050, 0, 0, 20 });
    // prompts of MXFP4 experts (GGML_CUDA_AMP_N32 with 4) with biases and the bounded SwiGLU, and without: rows that begin at any byte, tiles that end in the
    // middle of a chunk, a width no 8-bit activation can be cut into (1440, the three products one by one), down weights of other types
    out.push_back({ "moe", GGML_TYPE_MXFP4, 2880, 2880, 0, true,  GGML_TYPE_COUNT, 12, 0, 0, 512 });
    out.push_back({ "moe", GGML_TYPE_MXFP4, 2880, 1472, 0, true,  GGML_TYPE_COUNT, 16, 0, 0, 300 });
    out.push_back({ "moe", GGML_TYPE_MXFP4, 2880, 1440, 0, true,  GGML_TYPE_COUNT, 16, 0, 0, 512 });
    out.push_back({ "moe", GGML_TYPE_MXFP4, 1056, 1024, 0, true,  GGML_TYPE_COUNT, 32, 0, 0, 1024 });
    out.push_back({ "moe", GGML_TYPE_MXFP4, 1056, 1024, 0, true,  GGML_TYPE_Q8_0,  32, 0, 0, 513 });
    out.push_back({ "moe", GGML_TYPE_MXFP4, 1056, 992,  0, false, GGML_TYPE_COUNT, 32, 0, 0, 700 });
    out.push_back({ "moe", GGML_TYPE_MXFP4, 2048, 768,  0, false, GGML_TYPE_COUNT, 24, 0, 0, 1024 });
    out.push_back({ "moe", GGML_TYPE_MXFP4, 1024, 1280, 0, false, GGML_TYPE_Q4_K,  24, 0, 0, 700 });
    out.push_back({ "moe", GGML_TYPE_MXFP4, 2816, 704,  0, false, GGML_TYPE_COUNT, 64, 0, 1, 1024 });
    // rings of sliding windows: head size, KV heads, query heads per KV head, tokens, users, cells of the ring, of them visible
    for (const auto & s : { std::array<int, 7>{ 256, 8, 2, 1, 1, 5120, 1024 }, { 256, 8, 2, 1, 4, 5120, 1024 }, { 256, 8, 2, 1, 3, 2300, 512 }, { 256, 16, 2, 1, 2, 5120, 1024 }, { 256, 4, 2, 1, 8, 900, 512 }, { 256, 8, 2, 5, 1, 5120, 1024 },
            { 256, 8, 2, 8, 1, 3000, 1000 }, { 256, 8, 2, 1, 4, 700, 1024 }, { 128, 4, 8, 1, 1, 5120, 1024 }, { 128, 4, 8, 1, 4, 5120, 1024 }, { 128, 8, 4, 1, 3, 2300, 512 }, { 128, 2, 16, 1, 4, 5120, 2048 }, { 128, 2, 16, 3, 2, 4700, 300 },
            { 128, 4, 8, 4, 1, 5120, 1024 }, { 512, 4, 4, 1, 4, 5120, 1024 }, { 512, 1, 8, 1, 3, 4500, 512 }, { 512, 4, 4, 3, 1, 5120, 1024 } }) {
        for (int loud : { 0, 1 }) {
            test_def t = { s[0] == 128 ? "sj" : "sjw", GGML_TYPE_Q8_0, 0, s[5], 0, false, m % 3 == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[1], s[2], (int) (m % 3), s[3], s[4], s[0] == 512 ? 512 : 0, GGML_TYPE_COUNT, loud };
            t.arc = s[6];
            out.push_back(t);
            ++m;
        }
    }
    // the same on plain caches (GGML_CUDA_FATTN_WINDOW): type, head size, KV heads, query heads per KV head, tokens, users, cells of the ring, of them visible
    for (const auto & s : { std::array<int, 8>{ GGML_TYPE_F16, 128, 2, 16, 1, 1, 6144, 2048 }, { GGML_TYPE_F16, 128, 2, 16, 1, 4, 6144, 2048 }, { GGML_TYPE_F16, 128, 4, 8, 1, 1, 5120, 1024 }, { GGML_TYPE_F16, 64, 8, 8, 1, 3, 4352, 128 },
            { GGML_TYPE_F16, 128, 4, 7, 1, 2, 16384, 4096 }, { GGML_TYPE_Q8_0, 128, 4, 8, 1, 4, 5120, 1024 }, { GGML_TYPE_Q8_0, 128, 2, 16, 1, 1, 6144, 2048 }, { GGML_TYPE_Q8_0, 128, 8, 4, 1, 1, 1536, 1000 },
            { GGML_TYPE_Q8_0, 256, 8, 2, 1, 1, 5120, 1024 }, { GGML_TYPE_Q8_0, 256, 8, 2, 3, 1, 5120, 1024 }, { GGML_TYPE_Q8_0, 256, 16, 2, 1, 1, 5120, 1024 }, { GGML_TYPE_Q4_0, 256, 8, 2, 8, 1, 5120, 1024 }, { GGML_TYPE_Q8_0, 128, 4, 8, 4, 2, 5120, 512 },
            { GGML_TYPE_Q8_0, 256, 4, 2, 2, 4, 2560, 512 } }) {
        for (int loud : { 0, 1 }) {
            test_def t = { s[4] > 1 || s[1] == 256 ? "kvq" : "attn", (ggml_type) s[0], s[1], s[6], 0, false, m % 3 == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[2], s[3], 0, s[4], s[5], 0, GGML_TYPE_COUNT, loud };
            t.arc = s[7];
            out.push_back(t);
            ++m;
        }
    }
    // one token with more than 8 query heads per KV head of 256 or 512, and several: head size, KV heads, query heads per KV head, tokens, users, records, cells
    // behind them, output product
    for (const auto & s : { std::array<int, 8>{ 512, 1, 16, 1, 1, 3, 9000, 0 }, { 512, 1, 16, 1, 1, 180, 640, 1 }, { 512, 1, 16, 4, 1, 60, 300, 1 }, { 512, 2, 12, 1, 1, 12, 77, 0 }, { 512, 1, 16, 1, 3, 25, 900, 0 }, { 512, 1, 16, 1, 4, 60, 700, 1 }, { 512, 2, 12, 1, 2, 7, 200, 0 }, { 256, 2, 16, 1, 4, 12, 500, 0 }, { 512, 1, 16, 2, 1, 0, 200, 0 },
            { 256, 1, 16, 1, 1, 60, 1500, 1 }, { 256, 2, 10, 1, 1, 0, 300, 0 }, { 256, 1, 16, 3, 1, 90, 900, 1 } }) {
        for (int loud : { 0, 1 }) {
            out.push_back({ "sjw", GGML_TYPE_Q8_0, s[5], s[6], 0, false, s[7] ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[1], s[2], (int) (m++ % 3), s[3], s[4], s[0] == 512 ? 512 : 0, GGML_TYPE_COUNT, loud });
        }
    }
    // queries on their way to the attention in the launch of keys and values, 256-wide heads: KV heads, rotation, queries without the rotation of the cache, tokens, norm of K and Q, values rotated by position
    for (const auto & s : { std::array<int, 6>{ 8, GGML_ROPE_TYPE_NEOX, 0, 1, 1, 256 }, { 8, GGML_ROPE_TYPE_NEOX, 1, 1, 1, 256 }, { 4, GGML_ROPE_TYPE_NEOX, 0, 4, 1, 64 }, { 2, GGML_ROPE_TYPE_NORMAL, 0, 3, 0, 256 },
            { 16, GGML_ROPE_TYPE_NEOX, 0, 8, 1, 128 }, { 3, GGML_ROPE_TYPE_NEOX, 1, 40, 1, 256 }, { 2, GGML_ROPE_TYPE_NORMAL, 1, 127, 1, 256 }, { 2, GGML_ROPE_TYPE_NEOX, 0, 130, 1, 256 } }) {
        out.push_back({ "rows", GGML_TYPE_Q4_K, 1024, s[0], s[1], s[2] != 0, GGML_TYPE_COUNT, 256, s[5], 3, s[3], 1, s[4] ? 256 : 0, m++ % 3 == 2 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0 });
    }
    // F16 caches of 256- and 512-wide heads (GGML_CUDA_AMP_ATTN_WIDE): head size, KV heads, query heads per KV head, users, cells, of them visible (0: no window), product behind it
    for (const auto & s : { std::array<int, 7>{ 256, 2, 4, 1, 4608, 512, 1 }, { 256, 2, 4, 4, 4608, 512, 0 }, { 256, 1, 8, 1, 4608, 512, 1 }, { 256, 8, 2, 1, 5120, 1024, 0 }, { 256, 8, 2, 3, 2304, 1024, 1 }, { 256, 4, 5, 2, 800, 512, 0 },
            { 256, 2, 4, 1, 256, 0, 1 }, { 256, 2, 4, 1, 2048, 0, 0 }, { 256, 1, 16, 1, 1040, 0, 1 }, { 256, 2, 4, 1, 700, 1024, 0 }, { 512, 2, 4, 1, 7168, 0, 1 }, { 512, 2, 4, 4, 1536, 0, 1 }, { 512, 1, 16, 1, 9216, 0, 0 },
            { 512, 4, 4, 1, 4608, 512, 0 }, { 512, 1, 8, 2, 256, 0, 1 } }) {
        for (int loud : { 0, 1 }) {
            const int64_t cells = s[4]/16*16;
            test_def t = { "attn", GGML_TYPE_F16, s[0], cells, 0, false, s[6] ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[1], s[2], (int) (m++ % 4), 1, s[3], 0, GGML_TYPE_COUNT, loud };
            t.arc = s[5];
            out.push_back(t);
        }
    }
    // the gate of a per-layer embedding with the norm and the residual in front (mask 0), or on an activation of its own (mask 1): K, rows of W, tokens
    for (const auto & t : { std::array<int, 4>{ 2560, 256, 1, 0 }, { 2560, 256, 1, 1 }, { 1536, 256, 1, 0 }, { 2560, 256, 4, 0 }, { 1536, 256, 3, 1 }, { 1024, 128, 8, 0 }, { 3840, 256, 1, 0 }, { 4096, 480, 1, 0 }, { 2560, 256, 2, 0 } }) {
        for (int loud : { 0, 1 }) {
            test_def d = { "ple", GGML_TYPE_Q8_0, t[0], t[1], 0, false, GGML_TYPE_COUNT, 0, 0, t[3], t[2] };
            d.loud = loud;
            out.push_back(d);
        }
    }
    // the same with F32 matrices, rows of whole 512 values
    for (const auto & t : { std::array<int, 4>{ 1536, 256, 1, 0 }, { 1536, 256, 1, 1 }, { 1536, 256, 4, 0 }, { 2560, 256, 1, 0 }, { 1024, 128, 8, 0 }, { 2048, 256, 3, 1 },
            { 3584, 200, 2, 0 }, { 4096, 512, 1, 0 } }) {
        for (int loud : { 0, 1 }) {
            test_def d = { "ple", GGML_TYPE_F32, t[0], t[1], 0, false, GGML_TYPE_COUNT, 0, 0, t[3], t[2] };
            d.loud = loud;
            out.push_back(d);
        }
    }
    // Q, K and V of a layer with norms of all three, as the Gemma 4 E family: type of Q, type of K and V, K, head size, KV heads, query heads per KV head, 0 = own cache, 1 = that of
    // another layer (Q alone), 2 = no norm of V
    for (const auto & t : { std::array<int, 7>{ GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 2560, 256, 2, 4, 0 }, { GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 2560, 512, 2, 4, 0 }, { GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 2560, 256, 2, 4, 1 },
            { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, 1536, 256, 1, 8, 0 }, { GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, 2560, 512, 2, 4, 1 }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2560, 256, 2, 4, 0 }, { GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, 2560, 256, 2, 4, 0 },
            { GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, 2048, 128, 4, 4, 2 }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4096, 128, 8, 4, 2 }, { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 3840, 256, 8, 2, 0 } }) {
        out.push_back({ "eqkv", (ggml_type) t[0], t[2], 512, GGML_ROPE_TYPE_NEOX, false, (ggml_type) t[1], t[4], t[5], t[6], 1, 1, t[3] });
    }
    // the F16 cache of a latent attention, 512 + 64 channels of K, 512 of V: query heads, cells, users, query tokens; V its own or a view of K
    for (const auto & t : { std::array<int, 4>{ 20, 256, 1, 1 }, { 20, 4096, 1, 1 }, { 20, 7168, 4, 1 }, { 16, 1024, 1, 1 }, { 16, 2304, 3, 1 }, { 32, 2048, 2, 1 }, { 17, 512, 1, 1 }, { 2, 512, 1, 1 }, { 20, 24576, 1, 1 }, { 20, 512, 1, 3 } }) {
        for (int loud : { 0, 1 }) {
            out.push_back({ "mla", GGML_TYPE_F16, 576, t[1], 0, false, GGML_TYPE_COUNT, 1, t[0], (int) (m++ % 4), t[3], t[2], (int) (m % 3 != 0), GGML_TYPE_COUNT, loud });
        }
    }
    // what comes before that attention: K, query heads, channels of a head that K_B takes, rows of x; mask 1: the product of the latent K ran before K_B's
    for (const auto & t : { std::array<int, 4>{ 2048, 20, 192, 1 }, { 2048, 20, 192, 2 }, { 2048, 20, 192, 3 }, { 2048, 20, 192, 4 }, { 2048, 20, 192, 8 }, { 1536, 16, 128, 1 }, { 1536, 12, 128, 5 }, { 2560, 40, 192, 1 }, { 2016, 7, 256, 1 }, { 5120, 33, 128, 2 } }) {
        for (int first : { 0, 1 }) {
            out.push_back({ "mlaf", GGML_TYPE_Q8_0, t[0], 512, GGML_ROPE_TYPE_NORMAL, false, GGML_TYPE_COUNT, 1, t[1], first, t[3], 1, t[2] });
        }
    }
    // and what comes behind it: query heads, cells, users, channels of a head that V_B gives
    for (const auto & t : { std::array<int, 4>{ 20, 7168, 1, 256 }, { 20, 1024, 4, 256 }, { 20, 512, 2, 256 }, { 16, 2048, 1, 128 }, { 32, 1024, 3, 256 }, { 20, 512, 8, 256 } }) {
        for (int heads : { t[0], 40 }) { // 40 query heads: more than the launch takes, the generic attention
            out.push_back({ "mlab", GGML_TYPE_Q8_0, 576, t[1], 0, false, GGML_TYPE_Q4_K, 1, heads, 0, 1, t[2], t[3] });
        }
    }
    // Q8_0 products of one token on F32 values: odd numbers of rows, rows of 66 and 87 blocks, one, two and three rows; gate and up with GEGLU
    for (const auto & t : { std::array<int, 2>{ 2816, 2048 }, { 4096, 2816 }, { 2112, 2816 }, { 2784, 1023 }, { 32, 3 }, { 64, 2 }, { 2816, 1 } }) {
        out.push_back({ "mv", GGML_TYPE_Q8_0, t[0], t[1], 0, false });
    }
    for (const auto & t : { std::array<int, 2>{ 2816, 2112 }, { 2112, 8449 }, { 32, 1 } }) {
        for (int act : { 0, -1 }) {
            out.push_back({ "glu", GGML_TYPE_Q8_0, t[0], t[1], 0, false, GGML_TYPE_COUNT, 0, 0, act });
            if (t[1] <= t[0]) { // the result on the activation, behind its norm
                out.push_back({ "glu", GGML_TYPE_Q8_0, t[0], t[1], 0, false, GGML_TYPE_COUNT, 1, 0, act });
            }
        }
    }
    // the norm behind a layer and the next one in front of a product that takes F32 values
    for (const auto & t : { std::array<int, 3>{ 2816, 1, 1 }, { 2816, 1, 0 }, { 4096, 1, 1 }, { 1056, 1, 0 }, { 5376, 1, 1 }, { 2816, 3, 1 }, { 2816, 8, 0 } }) {
        out.push_back({ "post", GGML_TYPE_Q8_0, t[0], t[0], 0, false, GGML_TYPE_COUNT, 0, 0, t[2], t[1] });
    }
    // three products of Q8_0 weights on the rows of several users: K, rows of Q, of K and V, bias, users
    for (const auto & t : { std::array<int, 5>{ 2816, 4096, 2048, 0, 4 }, { 2816, 2048, 1024, 0, 3 }, { 3584, 3584, 512, 1, 4 }, { 2816, 4096, 1025, 0, 8 }, { 4096, 8192, 1024, 0, 5 }, { 2816, 1000, 777, 1, 7 } }) {
        out.push_back({ "qkv", GGML_TYPE_Q8_0, t[0], t[1], 0, t[3] != 0, GGML_TYPE_COUNT, t[2], 0, 0, t[4] });
    }
    // gate, up and GLU of several users with the result on the activation, behind its norm: K, rows, GEGLU, users
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS }) {
        for (const auto & t : { std::array<int, 4>{ 2816, 2112, 1, 4 }, { 3072, 1024, 0, 2 }, { 2816, 2112, 0, 7 } }) {
            out.push_back({ "glu", type, t[0], t[1], 0, false, GGML_TYPE_COUNT, 1, 0, t[2] ? -1 : 0, t[3] });
        }
    }
    // a layer of two halves, each with a norm, and one whose next norm has a factor and is read by a router: weights of the next product, K, rows of x, mask as in "post"
    for (const auto & t : { std::array<int, 4>{ GGML_TYPE_Q8_0, 2816, 1, 3 }, { GGML_TYPE_Q8_0, 2816, 1, 2 }, { GGML_TYPE_Q8_0, 2816, 4, 3 }, { GGML_TYPE_Q8_0, 4096, 8, 2 }, { GGML_TYPE_Q4_K, 2816, 1, 3 },
            { GGML_TYPE_Q4_K, 2816, 3, 2 }, { GGML_TYPE_Q4_0, 1056, 1, 3 }, { GGML_TYPE_Q8_0, 2816, 1, 4 }, { GGML_TYPE_Q8_0, 2816, 4, 4 }, { GGML_TYPE_Q4_K, 5376, 1, 5 }, { GGML_TYPE_Q8_0, 2816, 8, 7 } }) {
        out.push_back({ "post", (ggml_type) t[0], t[1], t[1], 0, false, GGML_TYPE_COUNT, 0, 0, t[3], t[2] });
    }
    // two or three norms of a layer's output, one behind the other, each with a reader of its own: weights of the dense net and of the experts, K, rows of x, mask as in "post" + 8
    for (const auto & t : { std::array<int, 5>{ GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, 2816, 1, 12 }, { GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, 2816, 4, 12 }, { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, 2816, 1, 13 },
            { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, 2816, 4, 13 }, { GGML_TYPE_IQ4_XS, GGML_TYPE_Q6_K, 2816, 1, 14 }, { GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, 2816, 3, 14 }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2816, 1, 12 },
            { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2816, 8, 12 }, { GGML_TYPE_Q4_0, GGML_TYPE_Q5_K, 2048, 1, 8 }, { GGML_TYPE_Q5_K, GGML_TYPE_Q4_0, 5376, 2, 9 }, { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 4096, 5, 10 },
            { GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS, 1024, 7, 15 } }) {
        out.push_back({ "post", (ggml_type) t[0], t[2], t[2], 0, false, (ggml_type) t[1], 0, 0, t[4], t[3] });
    }
    // Q8_0 caches of 256-wide heads (GGML_CUDA_AMP_ATTN_WIDE, bit 4): KV heads, query heads per KV head, users, cells, of them visible (0: no window), product behind it
    for (const auto & s : { std::array<int, 6>{ 8, 2, 1, 1536, 1024, 1 }, { 8, 2, 4, 1536, 1024, 0 }, { 16, 2, 1, 5120, 1024, 1 }, { 16, 2, 3, 1280, 1024, 1 }, { 4, 6, 1, 2048, 0, 0 }, { 2, 8, 2, 768, 512, 1 }, { 1, 8, 1, 4608, 512, 1 },
            { 1, 16, 1, 1040, 0, 0 }, { 8, 2, 1, 256, 0, 1 } }) {
        for (int loud : { 0, 1 }) {
            test_def t = { "attn", GGML_TYPE_Q8_0, 256, s[3], 0, false, s[5] ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[0], s[1], (int) (m++ % 4), 1, s[2], 0, GGML_TYPE_COUNT, loud };
            t.arc = s[4];
            out.push_back(t);
        }
    }
    // the selected experts of one and of a few tokens with weights of 2, 3 and 4 bits (GGML_CUDA_AMP_ME_IQ): gate and up, down
    const ggml_type small[][2] = { { GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS }, { GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS }, { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S }, { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S }, { GGML_TYPE_IQ2_S, GGML_TYPE_Q3_K },
                                   { GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS }, { GGML_TYPE_Q3_K, GGML_TYPE_Q2_K }, { GGML_TYPE_Q2_K, GGML_TYPE_IQ2_XXS }, { GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL } };
    for (int64_t n : { 1, 2, 4, 7 }) {
        for (const auto & t : small) {
            out.push_back({ "moe", t[0], n == 1 ? 2048 : 1024, 512, 0, false, t[1], 32, 0, 0, n });
        }
    }
    for (int64_t n : { 1, 3 }) {
        out.push_back({ "moe", GGML_TYPE_IQ4_XS, 1536, 768, 0, true, GGML_TYPE_COUNT, 24, 0, 0, n }); // biases, another activation
        out.push_back({ "moe", GGML_TYPE_IQ3_S,  1280, 256, 0, true, GGML_TYPE_COUNT, 24, 0, 0, n });
    }
    // 9 to 32 tokens, the check passes of several users with a drafter (GGML_CUDA_AMP_MEW): gate and up with the experts shared by tokens, down with the weighted sum.
    // Few experts give tiles of 4 routes and several tiles per expert, many give tiles of one route
    const ggml_type check[][2] = { { GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS }, { GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS }, { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S }, { GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL }, { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K },
                                   { GGML_TYPE_Q4_K, GGML_TYPE_Q4_K }, { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q6_K, GGML_TYPE_Q5_K }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } };
    for (int64_t n : { 9, 14, 24, 32 }) {
        for (const auto & t : check) {
            out.push_back({ "moe", t[0], n == 14 ? 2048 : 1024, n == 24 ? 768 : 512, 0, false, t[1], n == 9 ? 12 : n == 14 ? 64 : 24, 0, 0, n });
        }
    }
    // the experts of a prompt in these types (GGML_CUDA_AMP_MX_IQ): gate and up, down
    for (int64_t n : { 300, 1024, 2048 }) {
        out.push_back({ "moe", GGML_TYPE_IQ3_S,  2048, 512,  0, false, GGML_TYPE_IQ4_XS, 32, 0, 0, n });
        out.push_back({ "moe", GGML_TYPE_IQ4_XS, 1536, 1280, 0, false, GGML_TYPE_IQ3_S,  24, 0, 0, n });
        out.push_back({ "moe", GGML_TYPE_IQ3_S,  2304, 768,  0, false, GGML_TYPE_Q4_K,   32, 0, 0, n }); // rows of an odd number of superblocks
        out.push_back({ "moe", GGML_TYPE_Q4_K,   1280, 768,  0, false, GGML_TYPE_IQ4_XS, 24, 0, 0, n });
    }
    // Q8_0 rows that are no multiple of 256 values, 2 to 8 columns (amp-mq8n.cu): every other row begins 4 bytes off a multiple of 8, row counts that do not fill the last block
    for (int64_t cols : { 2, 3, 4, 5, 8 }) {
        for (int64_t K : { 32, 288, 2880 }) {
            out.push_back({ "mv", GGML_TYPE_Q8_0, K, K == 2880 ? 4099 : 65, 0, false, GGML_TYPE_COUNT, 0, 0, 0, cols });
        }
        out.push_back({ "qkv", GGML_TYPE_Q8_0, 2880, 4096, 0, true,  GGML_TYPE_COUNT, 512, 0, 0, cols });
        out.push_back({ "qkv", GGML_TYPE_Q8_0, 1056, 33,   0, false, GGML_TYPE_COUNT, 7, 0, 0, cols });
    }
    // prompts on such a cache (GGML_CUDA_AMP_SJ_TIER + 4): head size, KV heads, query heads per KV head, tokens, records per head, cells behind them, room in percent and runs
    for (const auto & s : { std::array<int, 7>{ 128, 4, 8, 38, 24, 300, 1001 }, { 128, 4, 8, 72, 14, 640, 1003 }, { 128, 4, 8, 104, 12, 1400, 304 }, { 128, 4, 8, 200, 14, 640, 1001 }, { 128, 4, 8, 260, 12, 500, 503 },
            { 128, 2, 16, 200, 20, 400, 1003 }, { 128, 2, 16, 256, 9, 1500, 104 }, { 128, 4, 8, 37, 12, 1400, 703 }, { 128, 4, 7, 140, 16, 300, 1002 }, { 256, 4, 6, 40, 20, 400, 1001 }, { 256, 4, 6, 109, 12, 130, 1003 },
            { 256, 2, 8, 70, 12, 1100, 404 }, { 256, 4, 6, 200, 10, 1400, 1003 }, { 256, 4, 6, 512, 6, 300, 1001 } }) {
        for (int loud : { 0, 1 }) {
            out.push_back({ s[0] == 128 ? "sj" : "sjw", GGML_TYPE_Q8_0, s[4], s[5], 0, false, m % 2 == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_COUNT, s[1], s[2], (int) (m % 3), s[3], 1, 0, GGML_TYPE_COUNT, loud, s[6] });
            ++m;
        }
    }
    return out;
}

// records of an SJ-KVaRN cache in a tiered buffer that has reached its last stage: host memory holds all of them, the card strips of 16 cells for which it has room
struct tier_buffer {
    ggml_context *        ctx = ggml_init({ 4*ggml_tensor_overhead(), nullptr, true });
    ggml_backend_buffer_t buf = nullptr;

    ~tier_buffer() {
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
    }

    void fill(ggml_backend_t backend, ggml_tensor * body, const std::vector<char> & bytes, uint32_t heads, size_t stride, int percent) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        const auto proc = [&](const char * name) { return ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), name); };
        const auto type  = (ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, const llama_kv_tier_spec *)) proc("ggml_backend_cuda_kv_tier_buffer_type");
        const auto map   = (bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t)) proc("ggml_backend_cuda_kv_tier_map_groups");
        const auto begin = (bool (*)(ggml_backend_buffer_t, const llama_kv_tier_cutover_params *)) proc("ggml_backend_cuda_kv_tier_begin_cutover");
        const auto step  = (bool (*)(ggml_backend_buffer_t, size_t, uint32_t, bool, ggml_backend_t)) proc("ggml_backend_cuda_kv_tier_step_cutover");
        GGML_ASSERT(type && map && begin && step);
        const llama_kv_tier_spec spec = llama_kv_tier_spec_lsa_strip(heads, stride);
        const uint32_t n = (uint32_t) (bytes.size()/stride);
        ggml_backend_buffer_type_t buft = type(dev, &spec);
        GGML_ASSERT(buft && n > 0);
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        GGML_ASSERT(buf && map(buf, n, nullptr));
        ggml_backend_tensor_set(body, bytes.data(), 0, bytes.size());
        llama_kv_tier_cutover_params cp{};
        cp.target_hot_units = std::max(1u, 8*n*(uint32_t) percent/100);
        cp.stage_units      = 0;
        cp.sink_units       = 0;
        cp.protect          = 1;
        cp.n_sealed_records = n;
        cp.meta_records     = n;
        GGML_ASSERT(begin(buf, &cp));
        for (int i = 0; !step(buf, (size_t) 64 << 20, n, false, nullptr); ++i) {
            GGML_ASSERT(i < 1000);
        }
    }
};

struct leaves {
    std::map<std::string, std::vector<float>> f;
};

static const std::vector<float> & gen(leaves & l, const std::string & name, size_t n, unsigned seed, float scale, float mean = 0.0f) {
    auto & v = l.f[name];
    if (v.empty()) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(mean, scale);
        v.resize(n);
        for (float & x : v) {
            x = nd(rng);
        }
    }
    return v;
}

// builds and runs the case; exact: weights dequantized to F32
static std::vector<std::vector<float>> run(ggml_backend_t backend, const test_def & c, bool exact) {
    leaves l;
    ggml_init_params pw = { ggml_tensor_overhead()*64, nullptr, true };
    ggml_context * cw = ggml_init(pw);
    ggml_init_params pg = { ggml_tensor_overhead()*256 + ggml_graph_overhead(), nullptr, true };
    ggml_context * cg = ggml_init(pg);

    struct init { ggml_tensor * t; std::vector<char> data; };
    std::vector<init> inits;
    tier_buffer tier;
    unsigned seed = 100;
    auto weight = [&](const char * name, int64_t K, int64_t rows_one, int64_t n_expert = 1) {
        const bool other = strcmp(name, c.kind == "moe" || c.kind == "mlp" ? "down" : c.kind == "attn" || c.kind == "kvq" || c.kind == "sj" || c.kind == "sjw" ? "wo" : "gate") == 0 || strcmp(name, "wv") == 0 || (c.kind == "eqkv" && strcmp(name, "wk") == 0);
        const ggml_type type = other && c.gate != GGML_TYPE_COUNT ? c.gate : c.type;
        const int64_t rows = rows_one*n_expert;
        std::vector<char> q(ggml_row_size(type, K)*rows);
        // the codebook search is slow: 61 rows, repeated
        const bool cb = type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S;
        // experts: 4099 rows (a prime), repeated, so no two experts have the same rows in the same places
        const int64_t nq = cb ? std::min<int64_t>(rows, 61) : n_expert > 1 ? std::min<int64_t>(rows, 4099) : rows;
        const auto & v = gen(l, name, K*nq, ++seed, 0.02f);
        const std::vector<float> im(cb ? K : 0, 1.0f);
        const int nt = std::max(1, (int) std::thread::hardware_concurrency()/2);
        std::vector<std::thread> th;
        ggml_quantize_init(type);
        for (int i = 0; i < nt; ++i) {
            th.emplace_back([&, i] {
                const int64_t r0 = nq*i/nt, r1 = nq*(i + 1)/nt;
                if (r1 > r0) {
                    ggml_quantize_chunk(type, v.data(), q.data(), r0*K, r1 - r0, K, cb ? im.data() : nullptr);
                }
            });
        }
        for (auto & t : th) { t.join(); }
        for (int64_t i = nq; i < rows; ++i) {
            memcpy(q.data() + i*ggml_row_size(type, K), q.data() + (i % nq)*ggml_row_size(type, K), ggml_row_size(type, K));
        }
        ggml_tensor * t = n_expert > 1 ? ggml_new_tensor_3d(cw, exact ? GGML_TYPE_F32 : type, K, rows_one, n_expert) :
                                         ggml_new_tensor_2d(cw, exact ? GGML_TYPE_F32 : type, K, rows);
        if (exact) {
            std::vector<char> f(K*rows*sizeof(float));
            if (type == GGML_TYPE_F32) {
                f = q;
            } else {
                ggml_get_type_traits(type)->to_float(q.data(), (float *) f.data(), K*rows);
            }
            inits.push_back({ t, std::move(f) });
        } else {
            inits.push_back({ t, std::move(q) });
        }
        return t;
    };
    auto vec = [&](const char * name, int64_t n, float scale, float mean = 0.0f, int64_t cols = 1) {
        const auto & v = gen(l, name, n*cols, ++seed, scale, mean);
        ggml_tensor * t = ggml_new_tensor_2d(cw, GGML_TYPE_F32, n, cols);
        inits.push_back({ t, std::vector<char>((const char *) v.data(), (const char *) (v.data() + n*cols)) });
        return t;
    };

    ggml_cgraph * gf = ggml_new_graph(cg);
    std::vector<ggml_tensor *> outs;
    std::vector<ggml_tensor *> kv;
    if (c.kind == "mv") {
        ggml_tensor * y = ggml_mul_mat(cg, weight("w", c.K, c.rows), vec("x", c.K, 1.0f, 0.0f, c.cols));
        if (c.bias) {
            y = ggml_add(cg, y, vec("b", c.rows, 0.5f));
        }
        ggml_build_forward_expand(gf, y);
        outs = { y };
    } else if (c.kind == "qkv") { // Q, K and V of a few rows
        ggml_tensor * x = vec("x", c.K, 1.0f, 0.0f, c.cols);
        for (const char * name : { "wq", "wk", "wv" }) {
            const int64_t rows = name[1] == 'q' ? c.rows : c.hkv;
            ggml_tensor * y = ggml_mul_mat(cg, weight(name, c.K, rows), x);
            if (c.bias) {
                y = ggml_add(cg, y, vec(name + 1, rows, 0.5f));
            }
            ggml_build_forward_expand(gf, y);
            outs.push_back(y);
        }
    } else if (c.kind == "glu") {
        ggml_tensor * x  = vec("x", c.K, 1.0f, 0.0f, c.cols);
        x = c.hkv ? ggml_mul(cg, ggml_rms_norm(cg, x, 1e-6f), vec("g", c.K, 0.2f, 1.0f)) : x;
        ggml_tensor * y;
        if (c.mask > 0) { // one matrix, the gate first
            ggml_tensor * gu = ggml_mul_mat(cg, weight("up", c.K, 2*c.rows), x);
            y = c.mask == 2 ? ggml_swiglu(cg, gu) : ggml_geglu_split(cg, ggml_view_2d(cg, gu, c.rows, c.cols, gu->nb[1], 0), ggml_view_2d(cg, gu, c.rows, c.cols, gu->nb[1], c.rows*sizeof(float)));
        } else {
            ggml_tensor * up = ggml_mul_mat(cg, weight("up", c.K, c.rows), x);
            ggml_tensor * gt = ggml_mul_mat(cg, weight("gate", c.K, c.rows), x);
            y = c.mask < 0 ? ggml_geglu_split(cg, gt, up) : ggml_swiglu_split(cg, gt, up);
            if (c.hkv) { // where the allocator of a scheduler puts a result that is no longer than the activation, which nothing reads any more
                y->view_src = x;
            }
        }
        ggml_build_forward_expand(gf, y);
        outs = { y };
    } else if (c.kind == "mlp") { // a prompt's feed-forward net: the last product alone is read
        ggml_tensor * x  = vec("x", c.K, 1.0f, 0.0f, c.cols);
        ggml_tensor * r  = nullptr;
        if (c.bias) { // the sum with the residual and the norm ahead of the net, with a third reader
            r = ggml_add(cg, x, vec("r", c.K, 0.5f, 0.0f, c.cols));
            x = ggml_mul(cg, ggml_rms_norm(cg, r, 1e-6f), vec("g", c.K, 0.2f, 1.0f));
        }
        ggml_tensor * up = ggml_mul_mat(cg, weight("up", c.K, c.rows), x);
        ggml_tensor * gt = ggml_mul_mat(cg, weight("gate", c.K, c.rows), x);
        ggml_tensor * y  = c.mask == 1 ? ggml_reglu_split(cg, gt, up) : c.mask == 2 ? ggml_geglu_split(cg, gt, up) : ggml_swiglu_split(cg, gt, up);
        ggml_tensor * dn = ggml_mul_mat(cg, weight("down", c.rows, c.K), y);
        ggml_build_forward_expand(gf, dn);
        outs = { dn };
        if (c.bias) {
            ggml_tensor * side = ggml_mul_mat(cg, weight("side", c.K, 256), x);
            ggml_build_forward_expand(gf, side);
            ggml_build_forward_expand(gf, outs[0] = ggml_add(cg, dn, r));
            outs.push_back(side);
        }
    } else if (c.kind == "gated") {
        const int64_t H = c.K/128, n = c.cols*c.streams;
        ggml_tensor * x = ggml_reshape_4d(cg, vec("x", c.K, 1.0f, 0.0f, n), 128, H, c.cols, c.streams);
        ggml_tensor * g = vec("g", 128, 0.2f, 1.0f);
        ggml_tensor * h = vec("h", 1024, 1.0f, 0.0f, n);
        if (c.mask == 2) {
            x = ggml_reshape_2d(cg, x, c.K, n);
        } else {
            x = ggml_mul(cg, ggml_rms_norm(cg, x, 1e-6f), g);
        }
        ggml_tensor * z = ggml_mul_mat(cg, weight("gate", 1024, c.K), h);
        z = c.mask == 2 ? z : ggml_reshape_4d(cg, z, 128, H, c.cols, c.streams);
        ggml_tensor * y = ggml_mul(cg, x, c.mask == 0 ? ggml_silu(cg, z) : ggml_sigmoid(cg, z));
        y = ggml_mul_mat(cg, weight("wo", c.K, c.rows), ggml_reshape_2d(cg, y, c.K, n));
        ggml_build_forward_expand(gf, y);
        outs = { y };
    } else if (c.kind == "post") {
        ggml_tensor * x = vec("x", 1024, 1.0f, 0.0f, c.cols);
        ggml_tensor * r = ggml_mul_mat(cg, weight("w1", 1024, c.K), x); // the residual, its memory is free after the sum
        ggml_tensor * o = ggml_mul_mat(cg, weight("w2", 1024, c.K), x);
        ggml_build_forward_expand(gf, r);
        if (c.mask & 2) { // the output is the sum of two halves with norms of their own
            ggml_tensor * u = ggml_mul_mat(cg, weight("w4", 1024, c.K), x);
            ggml_build_forward_expand(gf, o);
            ggml_build_forward_expand(gf, u);
            u = ggml_mul(cg, ggml_rms_norm(cg, u, 1e-6f), vec("g4", c.K, 0.3f, 1.0f));
            o = ggml_add(cg, u, ggml_mul(cg, ggml_rms_norm(cg, o, 1e-5f), vec("g5", c.K, 0.3f, 0.8f)));
        }
        ggml_tensor * h = ggml_add(cg, ggml_mul(cg, ggml_rms_norm(cg, o, 1e-6f), vec("g1", c.K, 0.2f, 1.0f)), r);
        h = c.mask & 1 ? ggml_mul(cg, h, vec("f", 1, 0.0f, 0.7f)) : h;
        if (c.mask & 8) { // with 4: the row of a router first
            ggml_tensor * router = c.mask & 4 ? ggml_mul(cg, ggml_scale(cg, ggml_rms_norm(cg, h, 1e-5f), 0.0188f), vec("g2", c.K, 0.2f, 1.0f)) : nullptr;
            if (router) {
                ggml_build_forward_expand(gf, router);
            }
            ggml_tensor * dense   = ggml_mul(cg, ggml_rms_norm(cg, h, 1e-6f), vec("g6", c.K, 0.2f, 0.9f));
            ggml_build_forward_expand(gf, dense);
            ggml_tensor * experts = ggml_mul(cg, ggml_rms_norm(cg, h, 1e-5f), vec("g7", c.K, 0.2f, 1.1f));
            ggml_build_forward_expand(gf, experts);
            ggml_tensor * y = ggml_mul_mat(cg, weight("w3", c.K, c.rows), dense);
            ggml_build_forward_expand(gf, y);
            if (router) {
                outs = { ggml_mul_mat(cg, vec("router", c.K, 1.0f, 0.0f, 128), router) };
                ggml_build_forward_expand(gf, outs[0]);
            }
            y = ggml_add(cg, ggml_add(cg, ggml_mul_mat(cg, weight("gate", c.K, c.rows), experts), y), h);
            ggml_build_forward_expand(gf, y);
            outs.push_back(y);
        } else {
            ggml_tensor * y = ggml_rms_norm(cg, h, 1e-5f);
            y = c.mask & 4 ? ggml_scale(cg, y, 0.0188f) : y; // the row a router reads
            y = ggml_mul(cg, y, vec("g2", c.K, 0.2f, 1.0f));
            y = c.mask & 4 ? ggml_mul_mat(cg, vec("router", c.K, 1.0f, 0.0f, 128), y) : ggml_add(cg, ggml_mul_mat(cg, weight("w3", c.K, c.rows), y), h);
            if (c.mask & 4) {
                ggml_build_forward_expand(gf, y);
                outs = { y };
                y = ggml_mul_mat(cg, weight("w3", c.K, c.rows), h);
            }
            ggml_build_forward_expand(gf, y);
            outs.push_back(y);
        }
    } else if (c.kind == "eqkv") {
        const int64_t D = c.head, G = c.hkv, H = G*c.r, cells = c.rows;
        ggml_tensor * x = ggml_mul_mat(cg, weight("w1", 1024, c.K), vec("x", 1024, 1.0f));
        x = ggml_mul(cg, ggml_rms_norm(cg, x, 1e-6f), vec("g1", c.K, 0.2f, 1.0f));
        ggml_tensor * pos = ggml_new_tensor_1d(cw, GGML_TYPE_I32, 1);
        const int32_t pv = 1234;
        inits.push_back({ pos, std::vector<char>((const char *) &pv, (const char *) (&pv + 1)) });
        ggml_tensor * idx = ggml_new_tensor_1d(cw, GGML_TYPE_I64, 1);
        const int64_t iv = 5;
        inits.push_back({ idx, std::vector<char>((const char *) &iv, (const char *) (&iv + 1)) });
        const auto rot = [&](ggml_tensor * t, const char * g) {
            return ggml_rope_ext(cg, ggml_mul(cg, ggml_rms_norm(cg, t, 1e-6f), vec(g, D, 0.2f, 1.0f)), pos, nullptr, D, c.rope, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        };
        ggml_tensor * q = rot(ggml_reshape_3d(cg, ggml_mul_mat(cg, weight("wq", c.K, D*H), x), D, H, 1), "gq");
        ggml_build_forward_expand(gf, q);
        ggml_tensor * at[2];
        ggml_tensor * p[2] = {};
        if (c.mask != 1) {
            p[0] = ggml_reshape_3d(cg, ggml_mul_mat(cg, weight("wk", c.K, D*G), x), D, G, 1);
            p[1] = ggml_reshape_3d(cg, ggml_mul_mat(cg, weight("wv", c.K, D*G), x), D, G, 1);
            p[0] = rot(p[0], "gk");
            p[1] = c.mask == 2 ? p[1] : ggml_rms_norm(cg, p[1], 1e-6f);
            ggml_build_forward_expand(gf, p[0]);
            ggml_build_forward_expand(gf, p[1]);
        }
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * cache = ggml_new_tensor_2d(cw, GGML_TYPE_F16, D*G, cells);
            std::vector<char> init(ggml_nbytes(cache), 0);
            const auto & v = gen(l, i == 0 ? "ck" : "cv", D*G*cells, ++seed, 1.0f);
            ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t *) init.data(), v.size());
            inits.push_back({ cache, std::move(init) });
            kv.push_back(cache);
            if (p[i]) {
                ggml_build_forward_expand(gf, ggml_set_rows(cg, cache, ggml_reshape_2d(cg, p[i], D*G, 1), idx));
            }
            at[i] = ggml_permute(cg, ggml_reshape_3d(cg, cache, D, G, cells), 0, 2, 1, 3);
        }
        std::vector<ggml_fp16_t> mh(cells, ggml_fp32_to_fp16(0.0f));
        ggml_tensor * m = ggml_new_tensor_2d(cw, GGML_TYPE_F16, cells, 1);
        inits.push_back({ m, std::vector<char>((const char *) mh.data(), (const char *) (mh.data() + cells)) });
        ggml_tensor * y = ggml_flash_attn_ext(cg, ggml_permute(cg, q, 0, 2, 1, 3), at[0], at[1], m, 1.0f/sqrtf((float) D), 0.0f, 0.0f);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        ggml_build_forward_expand(gf, y);
        outs = { y };
    } else if (c.kind == "mlaf") { // as the deepseek2 family: K_B is multiplied into Q, the cache keeps 512 latent channels behind a norm and 64 rotated ones
        const int64_t NO = c.head, L = 512, R = 64, H = c.r, n = c.cols, cells = c.rows;
        ggml_tensor * x = ggml_mul_mat(cg, weight("w1", 1024, c.K), vec("x", 1024, 1.0f, 0.0f, n));
        x = ggml_mul(cg, ggml_rms_norm(cg, x, 1e-5f), vec("g1", c.K, 0.2f, 1.0f));
        ggml_tensor * pos = ggml_new_tensor_1d(cw, GGML_TYPE_I32, n);
        ggml_tensor * idx = ggml_new_tensor_1d(cw, GGML_TYPE_I64, n);
        std::vector<int32_t> pv(n);
        std::vector<int64_t> iv(n);
        for (int64_t i = 0; i < n; ++i) {
            pv[i] = (int32_t) (1234 + 11*i);
            iv[i] = 5 + 3*i;
        }
        inits.push_back({ pos, std::vector<char>((const char *) pv.data(), (const char *) (pv.data() + n)) });
        inits.push_back({ idx, std::vector<char>((const char *) iv.data(), (const char *) (iv.data() + n)) });
        const auto rot = [&](ggml_tensor * t) { return ggml_rope_ext(cg, t, pos, nullptr, R, c.rope, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f); };
        ggml_tensor * q = ggml_reshape_3d(cg, ggml_mul_mat(cg, weight("wq", c.K, (NO + R)*H), x), NO + R, H, n);
        ggml_tensor * a = ggml_mul_mat(cg, weight("wa", c.K, L + R), x);
        if (c.mask == 1) {
            ggml_build_forward_expand(gf, a);
        }
        ggml_tensor * k = ggml_mul(cg, ggml_rms_norm(cg, ggml_view_2d(cg, a, L, n, a->nb[1], 0), 1e-5f), vec("gk", L, 0.2f, 1.0f));
        ggml_tensor * kp = rot(ggml_view_3d(cg, a, R, 1, n, a->nb[1], a->nb[1], L*sizeof(float)));
        ggml_tensor * qo = ggml_view_3d(cg, q, NO, H, n, q->nb[1], q->nb[2], 0);
        ggml_tensor * qp = rot(ggml_view_3d(cg, q, R, H, n, q->nb[1], q->nb[2], NO*sizeof(float)));
        qo = ggml_permute(cg, ggml_mul_mat(cg, weight("wb", NO, L, H), ggml_permute(cg, qo, 0, 2, 1, 3)), 0, 2, 1, 3);
        ggml_tensor * qc = ggml_concat(cg, qo, qp, 0);
        ggml_tensor * kc = ggml_concat(cg, ggml_reshape_3d(cg, k, L, 1, n), kp, 0);
        ggml_build_forward_expand(gf, qc);
        ggml_build_forward_expand(gf, kc);
        ggml_tensor * cache = ggml_new_tensor_2d(cw, GGML_TYPE_F16, L + R, cells);
        std::vector<char> init(ggml_nbytes(cache), 0);
        const auto & v = gen(l, "ck", (L + R)*cells, ++seed, 1.0f);
        ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t *) init.data(), v.size());
        inits.push_back({ cache, std::move(init) });
        kv.push_back(cache);
        ggml_build_forward_expand(gf, ggml_set_rows(cg, cache, ggml_reshape_2d(cg, kc, L + R, n), idx));
        std::vector<ggml_fp16_t> mh(cells*n, ggml_fp32_to_fp16(0.0f));
        ggml_tensor * m = ggml_new_tensor_2d(cw, GGML_TYPE_F16, cells, n);
        inits.push_back({ m, std::vector<char>((const char *) mh.data(), (const char *) (mh.data() + mh.size())) });
        ggml_tensor * ck = ggml_permute(cg, ggml_reshape_3d(cg, cache, L + R, 1, cells), 0, 2, 1, 3);
        ggml_tensor * cv = ggml_permute(cg, ggml_view_3d(cg, cache, L, 1, cells, cache->nb[1], cache->nb[1], 0), 0, 2, 1, 3);
        ggml_tensor * y = ggml_flash_attn_ext(cg, ggml_permute(cg, qc, 0, 2, 1, 3), ck, cv, m, 0.1f/sqrtf((float) (NO + R)), 0.0f, 0.0f);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        ggml_build_forward_expand(gf, y);
        outs = { y };
    } else if (c.kind == "mlab") {
        const int64_t NO = c.head, L = 512, H = c.r, n = c.rows, S = c.streams;
        const auto & v = gen(l, "ck", c.K*n*S, ++seed, 1.0f);
        std::vector<char> h(c.K*n*S*sizeof(ggml_fp16_t));
        ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t *) h.data(), v.size());
        ggml_tensor * t = ggml_new_tensor_4d(cw, GGML_TYPE_F16, c.K, 1, n, S);
        inits.push_back({ t, std::move(h) });
        ggml_tensor * q = ggml_new_tensor_4d(cw, GGML_TYPE_F32, c.K, 1, H, S);
        const auto & qv = gen(l, "q", c.K*H*S, ++seed, 1.5f);
        inits.push_back({ q, std::vector<char>((const char *) qv.data(), (const char *) (qv.data() + c.K*H*S)) });
        std::vector<ggml_fp16_t> mh(n*S);
        for (int64_t i = 0; i < n*S; ++i) {
            mh[i] = ggml_fp32_to_fp16((i + 3*(i/n)) % 4 == 1 ? -INFINITY : 0.0f);
        }
        ggml_tensor * m = ggml_new_tensor_4d(cw, GGML_TYPE_F16, n, 1, 1, S);
        inits.push_back({ m, std::vector<char>((const char *) mh.data(), (const char *) (mh.data() + mh.size())) });
        ggml_tensor * y = ggml_flash_attn_ext(cg, q, ggml_permute(cg, t, 0, 2, 1, 3), ggml_permute(cg, ggml_view_4d(cg, t, L, 1, n, S, t->nb[1], t->nb[2], t->nb[3], 0), 0, 2, 1, 3), m,
                1.0f/sqrtf((float) c.K), 0.0f, 0.0f);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        y = ggml_cont(cg, ggml_permute(cg, ggml_mul_mat(cg, weight("wb", L, NO, H), ggml_permute(cg, y, 0, 2, 1, 3)), 0, 2, 1, 3));
        ggml_tensor * o = ggml_mul_mat(cg, weight("gate", NO*H, 1024), ggml_reshape_2d(cg, y, NO*H, S));
        ggml_build_forward_expand(gf, o);
        outs = { y, o };
    } else if (c.kind == "ple") {
        ggml_tensor * x = vec("x", 1024, c.loud ? 30.0f : 1.0f, 0.0f, c.cols);
        ggml_tensor * r = ggml_mul_mat(cg, weight("w1", 1024, c.K), x);
        ggml_tensor * o = ggml_mul_mat(cg, weight("w2", 1024, c.K), x);
        ggml_tensor * e = vec("e", c.rows, 1.0f, 0.0f, 3*c.cols); // one part per layer
        ggml_build_forward_expand(gf, r);
        ggml_tensor * h = c.mask ? ggml_add(cg, o, r) : ggml_add(cg, ggml_mul(cg, ggml_rms_norm(cg, o, 1e-6f), vec("g1", c.K, 0.2f, 1.0f)), r);
        ggml_tensor * g = ggml_gelu(cg, ggml_mul_mat(cg, weight("w3", c.K, c.rows), h));
        g = ggml_mul(cg, g, ggml_view_2d(cg, e, c.rows, c.cols, e->nb[1], c.cols*e->nb[1]));
        ggml_tensor * y = ggml_add(cg, ggml_mul_mat(cg, weight("w4", c.rows, c.K), g), h);
        ggml_build_forward_expand(gf, y);
        outs = { y };
    } else if (c.kind == "rows") { // a prompt's keys and values on their way into an SJ-KVaRN cache, as llm_graph_context::build_attn
        const bool    wide = c.hkv == 256, multi = c.rope == GGML_ROPE_TYPE_MROPE || c.rope == GGML_ROPE_TYPE_IMROPE;
        const int64_t D = wide ? 256 : 128, H = c.rows, T = c.cols, cells = T + 17, axes = multi ? 4 : 1;
        ggml_tensor * x   = vec("x", c.K, 1.0f, 0.0f, T);
        ggml_tensor * pos = ggml_new_tensor_1d(cw, GGML_TYPE_I32, T*axes);
        ggml_tensor * idx = ggml_new_tensor_1d(cw, GGML_TYPE_I64, T);
        std::vector<int32_t> pv(T*axes);
        std::vector<int64_t> iv(T);
        for (int64_t i = 0; i < T*axes; ++i) {
            pv[i] = (int32_t) (1000 + i % T - 7*(i/T)); // other positions on every axis
        }
        for (int64_t i = 0; i < T; ++i) {
            iv[i] = (i <= 5 ? 5 : 5 + cells) - i + (i % c.streams)*cells; // from cell 5 down, then from the last one down
        }
        inits.push_back({ pos, std::vector<char>((const char *) pv.data(), (const char *) (pv.data() + T*axes)) });
        inits.push_back({ idx, std::vector<char>((const char *) iv.data(), (const char *) (iv.data() + T)) });
        ggml_tensor * r[2];
        for (int i = 1; i >= 0; --i) { // V ahead of K
            r[i] = ggml_mul_mat(cg, weight(i == 0 ? "wk" : "wv", c.K, D*H), x);
            if (c.bias) {
                r[i] = ggml_add(cg, r[i], vec(i == 0 ? "bk" : "bv", D*H, 0.5f));
            }
            r[i] = ggml_reshape_3d(cg, r[i], D, H, T);
            if (i == 0 && c.head) {
                r[i] = ggml_mul(cg, ggml_rms_norm(cg, r[i], 1e-6f), vec("gk", D, 0.2f, 1.0f));
            } else if (i == 1 && wide && c.mask) {
                r[i] = ggml_rms_norm(cg, r[i], 1e-6f);
            }
            if (i == 0 && multi) {
                int sec[4] = { 11, 11, 10, 0 };
                r[i] = ggml_rope_multi(cg, r[i], pos, nullptr, c.r, sec, c.rope, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            } else if (i == 0 && c.rope >= 0) {
                r[i] = ggml_rope_ext(cg, r[i], pos, nullptr, wide ? c.r : D, c.rope, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            }
            r[i] = ggml_turbo_wht(cg, wide ? r[i] : ggml_reshape_3d(cg, r[i], 2*D, H/2, T), 0, wide ? 256 : 128, nullptr);
            ggml_build_forward_expand(gf, r[i]);
        }
        if (c.mask == 3 && !wide) { // the queries of these tokens, between the products and the cache writes
            ggml_tensor * q = ggml_mul_mat(cg, weight("wq", c.K, 2*D*H), x);
            if (c.bias) {
                q = ggml_add(cg, q, vec("bq", 2*D*H, 0.5f));
            }
            q = ggml_reshape_3d(cg, q, D, 2*H, T);
            if (c.head) {
                q = ggml_mul(cg, ggml_rms_norm(cg, q, 1e-6f), vec("gq", D, 0.2f, 1.0f));
            }
            q = ggml_rope_ext(cg, q, pos, nullptr, D, c.rope, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_build_forward_expand(gf, q);
            outs = { q };
        } else if (c.mask == 3) {
            ggml_tensor * q = ggml_reshape_3d(cg, ggml_mul_mat(cg, weight("wq", c.K, 2*D*H), x), D, 2*H, T);
            if (c.head) {
                q = ggml_mul(cg, ggml_rms_norm(cg, q, 1e-6f), vec("gq", D, 0.2f, 1.0f));
            }
            q = ggml_rope_ext(cg, q, pos, nullptr, c.r, c.rope, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            q = c.bias ? q : ggml_turbo_wht(cg, q, 0, 256, nullptr); // the attention may do this itself
            ggml_build_forward_expand(gf, q);
            outs = { q };
        }
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * cache = ggml_new_tensor_3d(cw, exact ? GGML_TYPE_F32 : c.cache, D*H, cells, c.streams);
            inits.push_back({ cache, std::vector<char>(ggml_nbytes(cache), 0) });
            kv.push_back(cache);
            ggml_tensor * all = c.streams > 1 ? ggml_reshape_2d(cg, cache, D*H, cells*c.streams) : cache;
            ggml_build_forward_expand(gf, ggml_set_rows(cg, all, ggml_view_2d(cg, r[i], D*H, T, r[i]->nb[2], 0), idx));
        }
    } else if (c.kind == "attn" || c.kind == "kvq" || c.kind == "mla") {
        const int64_t D = c.K, H = (int64_t) c.hkv*c.r, n = c.rows, S = c.streams;
        ggml_tensor * p[2];
        for (int i = 0; i < (c.kind == "mla" && c.head ? 1 : 2); ++i) { // [D, KV heads, cells, streams], as the KV cache lies in memory
            const int64_t D = c.kind == "mla" && i == 1 ? 512 : c.K;
            const auto & v = gen(l, i == 0 ? "k" : "v", D*c.hkv*n*S, ++seed, 1.0f);
            std::vector<char> h(ggml_row_size(c.type, D)*c.hkv*n*S);
            if (c.type == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t *) h.data(), v.size());
            } else {
                ggml_quantize_chunk(c.type, v.data(), h.data(), 0, c.hkv*n*S, D, nullptr);
            }
            ggml_tensor * t = ggml_new_tensor_4d(cw, exact ? GGML_TYPE_F32 : c.type, D, c.hkv, n, S);
            if (exact) {
                std::vector<char> f(v.size()*sizeof(float));
                ggml_get_type_traits(c.type)->to_float(h.data(), (float *) f.data(), v.size());
                inits.push_back({ t, std::move(f) });
            } else {
                inits.push_back({ t, std::move(h) });
            }
            p[i] = ggml_permute(cg, t, 0, 2, 1, 3);
            if (c.kind == "mla" && c.head) { // V is a part of K, as the model has it
                p[1] = ggml_permute(cg, ggml_view_4d(cg, t, 512, c.hkv, n, S, t->nb[1], t->nb[2], t->nb[3], 0), 0, 2, 1, 3);
            }
        }
        const int64_t T = c.cols;
        const auto & qv = gen(l, "q", D*H*T*S, ++seed, c.loud ? 600.0f : 1.5f);
        ggml_tensor * q = ggml_new_tensor_4d(cw, GGML_TYPE_F32, D, T, H, S);
        inits.push_back({ q, std::vector<char>((const char *) qv.data(), (const char *) (qv.data() + D*H*T*S)) });
        std::vector<float> mv(n*T*S);
        for (int64_t t = 0; t < T*S; ++t) { // 0: causal, 1: half of the cells and holes, 2: one cell, 3: all
            const int mask = (c.mask + t/T) % 4; // a pattern of its own for every stream
            for (int64_t i = 0; i < n; ++i) {
                const bool hidden = c.arc ? (i - n*(3*(t/T) + 5)/7 - t % T + 2*n) % n >= c.arc || (c.loud && (i + 5*t) % 16 != 3) : c.loud == 2 ? i >= n/8 + t && i < n - n/8 + t : c.loud ? (i + 5*t) % 16 != 3 : mask == 0 ? i >= n - n/40 - (T - 1 - t % T) && i > 0 : mask == 1 ? i < n/2 || i % 7 == 3 : mask == 2 ? i != (n/3 + t) % n : false;
                mv[t*n + i] = hidden ? -INFINITY : 0.0f;
            }
        }
        std::vector<ggml_fp16_t> mh(n*T*S);
        ggml_fp32_to_fp16_row(mv.data(), mh.data(), n*T*S);
        ggml_tensor * m = ggml_new_tensor_4d(cw, GGML_TYPE_F16, n, T, 1, S);
        if (c.arc) {
            ggml_kq_mask_set_window(m, c.arc);
        }
        inits.push_back({ m, std::vector<char>((const char *) mh.data(), (const char *) (mh.data() + n*T*S)) });
        ggml_tensor * y = ggml_flash_attn_ext(cg, q, p[0], p[1], m, 1.0f/sqrtf((float) D), 0.0f, 0.0f);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        if (c.bias) { // below, near and above the largest logit of a row
            ggml_flash_attn_ext_set_sinks(y, vec("sinks", H, 4.0f, 3.0f));
        }
        ggml_build_forward_expand(gf, y);
        outs = { y };
        if (c.gate != GGML_TYPE_COUNT) {
            ggml_tensor * o = ggml_mul_mat(cg, weight("wo", D*H, 1024), ggml_reshape_2d(cg, y, D*H, T*S));
            ggml_build_forward_expand(gf, o);
            if (prompt_act(c)) { // the product alone reads the attention
                outs = { o };
            } else {
                outs.push_back(o);
            }
        }
    } else if (c.kind == "moe") {
        const int64_t E = c.hkv, T = c.cols, top = 8;
        ggml_tensor * h  = ggml_add(cg, vec("h", c.K, 1.0f, 0.0f, T), vec("h0", c.K, 0.5f, 0.0f, T));
        ggml_tensor * n1 = ggml_mul(cg, ggml_rms_norm(cg, h, 1e-6f), vec("g1", c.K, 0.2f, 1.0f));
        ggml_tensor * rs = ggml_scale(cg, h, 0.01f); // a small residual, so that the experts' error shows
        ggml_build_forward_expand(gf, rs);
        ggml_build_forward_expand(gf, n1);
        const auto & rv = gen(l, "router", c.K*E, ++seed, 0.05f);
        ggml_tensor * router = ggml_new_tensor_2d(cw, GGML_TYPE_F32, c.K, E);
        inits.push_back({ router, std::vector<char>((const char *) rv.data(), (const char *) (rv.data() + c.K*E)) });
        ggml_tensor * probs = ggml_mul_mat(cg, router, n1);
        probs = c.bias ? ggml_add(cg, probs, vec("rb", E, 0.5f)) : ggml_soft_max(cg, probs); // bias: gpt-oss, softmax over the selected experts
        ggml_tensor * sel   = ggml_argsort_top_k(cg, probs, top);
        ggml_tensor * w     = ggml_get_rows(cg, ggml_reshape_3d(cg, probs, 1, E, T), sel);
        w = ggml_reshape_2d(cg, w, top, T);
        w = c.bias ? ggml_soft_max(cg, w) : ggml_div(cg, w, ggml_clamp(cg, ggml_sum_rows(cg, w), 6.103515625e-5f, INFINITY));
        w = ggml_reshape_3d(cg, w, 1, top, T);
        ggml_build_forward_expand(gf, w);
        const auto product = [&](const char * name, ggml_tensor * m, ggml_tensor * y) {
            ggml_tensor * r = ggml_mul_mat_id(cg, m, y, sel);
            return c.bias ? ggml_add_id(cg, r, vec(name, m->ne[1], 0.5f, 0.0f, E), sel) : r;
        };
        ggml_tensor * x  = ggml_reshape_3d(cg, n1, c.K, 1, T);
        ggml_tensor * act;
        if (c.mask != 0) { // one matrix, the gate first. 1: GEGLU of two views, 2: SwiGLU of the product
            ggml_tensor * gu = ggml_mul_mat_id(cg, weight("gate_up", c.K, 2*c.rows, E), x, sel);
            act = c.mask == 2 ? ggml_swiglu(cg, gu) : ggml_geglu_split(cg, ggml_view_3d(cg, gu, c.rows, top, T, gu->nb[1], gu->nb[2], 0),
                    ggml_view_3d(cg, gu, c.rows, top, T, gu->nb[1], gu->nb[2], c.rows*sizeof(float)));
        } else {
            ggml_tensor * up = product("up_b", weight("up", c.K, c.rows, E), x);
            ggml_tensor * gt = product("gate_b", weight("gate", c.K, c.rows, E), x);
            act = c.bias ? ggml_swiglu_oai(cg, gt, up, 1.702f, 7.0f) : ggml_swiglu_split(cg, gt, up);
        }
        ggml_tensor * dn = product("down_b", weight("down", c.rows, c.K, E), act);
        ggml_tensor * ex = ggml_mul(cg, dn, w);
        ggml_build_forward_expand(gf, ex);
        ggml_tensor * sum;
        if (T <= 8) { // as llm_graph_context::build_moe_ffn
            sum = ggml_reshape_2d(cg, ggml_sum_rows(cg, ggml_cont(cg, ggml_permute(cg, ex, 1, 0, 2, 3))), c.K, T);
        } else {
            ggml_tensor * part[8];
            for (int64_t i = 0; i < top; ++i) {
                part[i] = ggml_view_2d(cg, ex, c.K, T, ex->nb[2], i*ex->nb[1]);
                ggml_build_forward_expand(gf, part[i]);
            }
            sum = part[0];
            for (int64_t i = 1; i < top; ++i) {
                sum = ggml_add(cg, sum, part[i]);
                ggml_build_forward_expand(gf, sum);
            }
        }
        ggml_tensor * y = ggml_add(cg, sum, rs);
        ggml_build_forward_expand(gf, y);
        outs = { y };
    } else if (c.kind == "heads") {
        const int64_t D = c.head, G = c.hkv, H = G*c.r, T = c.cols, cells = 2*T + 7;
        const bool sections = (c.rope & GGML_ROPE_TYPE_MROPE) != 0;
        const std::vector<int32_t> pv = [&] {
            std::vector<int32_t> v(T*(sections ? 4 : 1));
            for (int64_t i = 0; i < (int64_t) v.size(); ++i) { v[i] = (int32_t) (i < T ? 7*i + 30000 : (i*13) % 997); }
            return v;
        }();
        ggml_tensor * pos = ggml_new_tensor_1d(cw, GGML_TYPE_I32, pv.size());
        inits.push_back({ pos, std::vector<char>((const char *) pv.data(), (const char *) (pv.data() + pv.size())) });
        std::vector<int64_t> iv(T);
        for (int64_t i = 0; i < T; ++i) { iv[i] = (i*2 + 3) % cells; } // rows apart from each other, not in order
        ggml_tensor * idx = ggml_new_tensor_1d(cw, GGML_TYPE_I64, T);
        inits.push_back({ idx, std::vector<char>((const char *) iv.data(), (const char *) (iv.data() + T)) });
        int sec[4] = { (int) D/8, (int) D/8 + (int) D/16, (int) D/8 + (int) D/16, 0 };
        ggml_tensor * ff = c.mask == 2 ? vec("ff", D/2, 0.5f, 4.0f) : nullptr; // LongRoPE factors
        const float fs = c.mask ? 0.25f : 1.0f, ext = c.mask == 1 ? 1.0f : 0.0f; // 1: YaRN
        ggml_tensor * s[3] = { vec("q", D*H, 1.5f, 0.0f, T), vec("k", D*G, 1.5f, 0.0f, T), vec("v", D*G, 1.5f, 0.0f, T) };
        ggml_tensor * h[2];
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * x = ggml_reshape_3d(cg, s[i], D, i == 0 ? H : G, T);
            x = ggml_mul(cg, ggml_rms_norm(cg, x, 1e-6f), vec(i == 0 ? "gq" : "gk", D, 0.2f, 1.0f));
            h[i] = sections ? ggml_rope_multi(cg, x, pos, ff, D, sec, c.rope, 32768, 1e6f, fs, ext, 1.0f, 32.0f, 1.0f) :
                              ggml_rope_ext(cg, x, pos, ff, D, c.rope, 32768, 1e6f, fs, ext, 1.0f, 32.0f, 1.0f);
            ggml_build_forward_expand(gf, h[i]);
        }
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * cache = ggml_new_tensor_2d(cw, GGML_TYPE_F16, D*G, cells);
            inits.push_back({ cache, std::vector<char>(ggml_nbytes(cache), 0) });
            kv.push_back(cache);
            ggml_build_forward_expand(gf, ggml_set_rows(cg, cache, ggml_reshape_2d(cg, i == 0 ? h[1] : s[2], D*G, T), idx));
        }
        outs = { h[0] };
    } else if (c.kind == "sj" || c.kind == "sjw") {
        // as llama-graph.cpp builds it: llm_graph_sj_pair_pack_q, SJKV128 decode split, llm_graph_sj_pair_unpack
        // sjw: heads of 256, one node that rotates by itself
        // several users: a cache each, u records less and 16*u cells less for user u, the queries of one user behind those of the other
        const int64_t U = c.streams, nr = c.cols, T = U*nr;
        const bool    one = c.kind == "sjw";
        const int64_t D = 128, P = one ? c.hkv : c.hkv/2, g = c.r, H = c.hkv*g, G = 128, S = c.mask == 2 ? 0 : 128;
        const int64_t W = one && c.head ? c.head : 2*D; // channels of a record
        const auto recs  = [&](int64_t u) { return std::max<int64_t>(c.K - u, 0); };
        const auto cells = [&](int64_t u) { return (c.loud == 2 ? 0 : S + recs(u)*G) + std::max<int64_t>(c.rows - 16*u, nr); };
        const auto wide  = [&](int64_t u) { return (int64_t) GGML_PAD(cells(u), 256); };
        const int64_t cap = GGML_PAD(c.rows + 200, G);
        // a record: codes of K and V, scales and zero points of K's channels, K's of the cells, V's channels, scales and zero points of V's cells
        const int64_t k_scale = W*G, k_zero = k_scale + 2*W, k_tok = k_zero + 2*W, v_ch = k_tok + 2*G, v_scale = v_ch + 2*W, v_zero = v_scale + 2*G, rec = v_zero + 2*G;
        const bool table = c.mask == 1 || U > 1; // records in any order
        std::mt19937 rng(++seed);
        const auto uni = [&](float lo, float hi) { return lo + (hi - lo)*(float) (rng()/4294967296.0); };
        const auto raw = [&](ggml_type type, std::array<int64_t, 3> ne, std::vector<char> data) {
            ggml_tensor * t = ggml_new_tensor_3d(cw, type, ne[0], ne[1], ne[2]);
            GGML_ASSERT(ggml_nbytes(t) == data.size());
            inits.push_back({ t, std::move(data) });
            return t;
        };
        const auto cast = [](const auto & v) { return std::vector<char>((const char *) v.data(), (const char *) (v.data() + v.size())); };
        ggml_tensor * p[2];
        for (int i = 0; i < 2; ++i) {
            std::vector<float> v(W*P*(S + cap)*U);
            for (float & x : v) { x = uni(-1.0f, 1.0f); }
            std::vector<char> h(ggml_row_size(c.type, v.size()));
            ggml_quantize_chunk(c.type, v.data(), h.data(), 0, (S + cap)*P*U, W, nullptr);
            p[i] = ggml_permute(cg, ggml_reshape_4d(cg, raw(c.type, { W, P, (S + cap)*U }, std::move(h)), W, P, S + cap, U), 0, 2, 1, 3);
        }
        const int64_t pool = c.K + (table ? 3 : 0);
        std::vector<char> bytes(std::max<int64_t>(rec*P*pool*U, 16));
        for (int64_t i = 0; i < P*pool*U; ++i) {
            char * r = bytes.data() + i*rec;
            const auto put = [&](size_t off, float x) { const ggml_fp16_t h = ggml_fp32_to_fp16(x); memcpy(r + off, &h, 2); };
            for (int64_t b = 0; b < W*G; ++b) { r[b] = (char) (rng() & 0xFF); }
            for (int64_t d = 0; d < W; ++d) {
                put(k_scale + 2*d, uni(0.02f, 0.08f));
                put(k_zero + 2*d, uni(-0.6f, -0.2f));
                put(v_ch + 2*d, uni(0.5f, 1.5f));
            }
            for (int64_t t = 0; t < G; ++t) {
                put(k_tok + 2*t, uni(0.5f, 1.5f));
                put(v_scale + 2*t, uni(0.02f, 0.08f));
                put(v_zero + 2*t, uni(-0.6f, -0.2f));
            }
        }
        const int64_t nb = bytes.size();
        ggml_tensor * body = nullptr;
        if (c.tier && !ggml_backend_is_cpu(backend) && !getenv("TEST_AMP_MV_NO_TIER")) { // without the tier the same kernel must give the same bits
            body = ggml_new_tensor_3d(tier.ctx, GGML_TYPE_I8, nb, 1, 1);
            tier.fill(backend, body, bytes, (uint32_t) P, (size_t) (rec*P), c.tier/10);
        } else {
            body = raw(GGML_TYPE_I8, { nb, 1, 1 }, std::move(bytes));
        }
        body->op_params[7] = GGML_TYPE_F32;
        const int64_t n_dd = GGML_SJKVARN_DESC_N_ENTRIES + (table ? c.K : 0), n_kv = wide(0);
        std::vector<int32_t> all_dd;
        std::vector<ggml_fp16_t> mv(n_kv*T);
        for (int64_t u = 0; u < U; ++u) {
            const int64_t N = cells(u), Ku = recs(u);
            std::vector<int32_t> dd(n_dd, 0);
            dd[GGML_SJKVARN_DESC_S] = S; dd[GGML_SJKVARN_DESC_CAP] = cap; dd[GGML_SJKVARN_DESC_B] = S + Ku*G; dd[GGML_SJKVARN_DESC_N] = N;
            dd[GGML_SJKVARN_DESC_QPOS0] = N - nr; dd[GGML_SJKVARN_DESC_G] = G; dd[GGML_SJKVARN_DESC_D] = W; dd[GGML_SJKVARN_DESC_RECBYTES] = rec;
            dd[GGML_SJKVARN_DESC_HKV] = P; dd[GGML_SJKVARN_DESC_BODY_TYPE] = GGML_TYPE_F32; dd[GGML_SJKVARN_DESC_TYPE_K] = dd[GGML_SJKVARN_DESC_TYPE_V] = c.type;
            dd[GGML_SJKVARN_DESC_TABLE] = table;
            for (int64_t i = 0; table && i < Ku; ++i) {
                dd[GGML_SJKVARN_DESC_N_ENTRIES + i] = (int32_t) (u*pool + ((i*2 + 1) % pool == pool - 1 && Ku > 1 ? pool - 1 : Ku - 1 - i));
            }
            const int64_t from = N*(3*u + 2)/7; // arc: the first cell the first token sees; the window goes round the end of the ring
            const auto outside = [&](int64_t i, int64_t k) { return i >= N || (i - from - k + N) % N >= std::min<int64_t>(c.arc, N - nr) || (c.loud == 1 && (i + 5*(u*nr + k)) % 16 != 3); };
            if (c.arc != 0) { // as llama_kv_cache::sj_kvarn_window_arc
                const int64_t strips = (N + 15)/16;
                int64_t first = -1, last = 0, gap = 0, behind = 0;
                for (int64_t j = 0; j < strips; ++j) {
                    bool live = false;
                    for (int64_t i = 16*j; i < std::min(N, 16*j + 16); ++i) {
                        for (int64_t k = 0; k < nr; ++k) { live |= !outside(i, k); }
                    }
                    if (live) {
                        if (first < 0) {
                            first = j;
                        } else if (j - last - 1 > gap) {
                            gap    = j - last - 1;
                            behind = j;
                        }
                        last = j;
                    }
                }
                const int64_t line = last - first + 1, round = strips - gap;
                dd[GGML_SJKVARN_DESC_B_OLD] = (int32_t) (round < line ? behind | round << 16 : first | line << 16);
                dd[GGML_INKSJ_DESC_FLAGS]   = GGML_INKSJ_DESC_FLAG_ARC;
            }
            all_dd.insert(all_dd.end(), dd.begin(), dd.end());
            for (int64_t k = 0; k < nr; ++k) {
                for (int64_t i = 0; i < n_kv; ++i) {
                    const bool hidden = c.arc != 0 ? outside(i, k) : i > N - nr + k || (c.loud == 1 && i < N - nr && (i + 5*(u*nr + k)) % 16 != 3) || (c.mask == 1 && nr > 1 && i < N - nr && (i/50 + k) % 5 == 0); // the tokens of a step see different cells
                    mv[(u*nr + k)*n_kv + i] = ggml_fp32_to_fp16(hidden ? -INFINITY : 0.0f);
                }
            }
        }
        ggml_tensor * desc = raw(GGML_TYPE_I32, { n_dd, U, 1 }, cast(all_dd));
        ggml_tensor * mask = raw(GGML_TYPE_F16, { n_kv, T, 1 }, cast(mv));
        if (one) {
            const auto & qw = gen(l, "q", W*H*T, ++seed, c.loud ? 600.0f : 2.0f);
            ggml_tensor * qs = ggml_scale(cg, raw(GGML_TYPE_F32, { W*H, T, 1 }, cast(qw)), 1.0f); // in the graph's memory, which the results may want
            qs = ggml_permute(cg, ggml_reshape_4d(cg, qs, W, H, nr, U), 0, 2, 1, 3);
            ggml_tensor * y = nullptr;
            for (int64_t u = 0; u < U; ++u) {
                const auto user = [&](ggml_tensor * x) {
                    return U == 1 ? x : ggml_view_4d(cg, x, x->ne[0], x->ne[1], x->ne[2], 1, x->nb[1], x->nb[2], x->nb[3], u*x->nb[3]);
                };
                ggml_tensor * m = U == 1 ? mask : ggml_view_2d(cg, mask, wide(u), 1, mask->nb[1], u*mask->nb[1]);
                ggml_tensor * f = ggml_flash_attn_ext(cg, user(qs), user(p[0]), user(p[1]), m, 1.0f/16.0f, 0.0f, 0.0f);
                ggml_prec_set_acc(f, GGML_PREC_F32);
                ggml_flash_attn_ext_set_sj_kvarn(f, body, U == 1 ? desc : ggml_view_1d(cg, desc, n_dd, u*desc->nb[1]), 4, 4, (int32_t) wide(u));
                ggml_flash_attn_ext_set_sj_kvarn_rot(f, 256);
                ggml_build_forward_expand(gf, f);
                y = y ? ggml_concat(cg, y, f, 3) : f;
            }
            y = ggml_reshape_2d(cg, y, W*H, T);
            ggml_build_forward_expand(gf, y);
            outs = { y };
            if (c.gate != GGML_TYPE_COUNT) {
                outs.push_back(ggml_mul_mat(cg, weight("wo", W*H, 1024), y));
                ggml_build_forward_expand(gf, outs.back());
            }
        } else {
            const auto & qv = gen(l, "q", D*H*T, ++seed, c.loud ? 600.0f : 2.0f);
            ggml_tensor * q = raw(GGML_TYPE_F32, { D*H, T, 1 }, cast(qv));
            if (c.bias) {
                q = ggml_add(cg, q, vec("bq", D*H, 0.5f));
            }
            q = ggml_reshape_3d(cg, q, D, H, T);
            if (c.head) {
                q = ggml_mul(cg, ggml_rms_norm(cg, q, 1e-6f), vec("gq", D, 0.2f, 1.0f));
            }
            if (nr >= 128 ? c.rope >= 0 : nr > 8 && c.rope > 0) {
                std::vector<int32_t> at(T);
                for (int64_t i = 0; i < T; ++i) { at[i] = (int32_t) (1000 + 3*i); }
                q = ggml_rope_ext(cg, q, raw(GGML_TYPE_I32, { T, 1, 1 }, cast(at)), nullptr, D, c.rope, 32768, 1e6f, c.mask == 1 ? 0.25f : 1.0f, c.mask == 1 ? 1.0f : 0.0f, 1.0f, 32.0f, 1.0f);
            }
            const size_t F = sizeof(float);
            ggml_tensor * w  = ggml_pad_ext(cg, ggml_view_4d(cg, q, D, 1, H, T, q->nb[1], q->nb[1], q->nb[2], 0), 0, 0, 1, 1, 0, 0, 0, 0);
            ggml_tensor * pk = ggml_reshape_3d(cg, ggml_cont(cg, ggml_view_4d(cg, w, 2*D, g, 2, P*T, 3*D*F, (3*D*g - D)*F, 6*D*g*F, D*F)), 2*D, H, T);
            ggml_tensor * q4 = ggml_reshape_4d(cg, ggml_turbo_wht(cg, pk, 0, 128, nullptr), 2*D, 2*g, P, T);
            ggml_tensor * cat = nullptr;
            const bool packed = g <= 4 || nr > 8; // llm_graph_sj_pair_split_chunks: one node for both halves
            for (int side = 0; side < (packed ? 1 : 2); ++side) {
                ggml_tensor * qs = packed ? q4 : ggml_cont(cg, ggml_view_4d(cg, q4, 2*D, g, P, T, q4->nb[1], q4->nb[2], q4->nb[3], side*g*q4->nb[1]));
                const int64_t n  = qs->ne[1]*P;
                qs = ggml_permute(cg, ggml_reshape_4d(cg, qs, 2*D, n, nr, U), 0, 2, 1, 3);
                const auto user = [&](ggml_tensor * x, int64_t ne0, int64_t u) {
                    return U == 1 ? x : ggml_view_4d(cg, x, ne0, x->ne[1], x->ne[2], 1, x->nb[1], x->nb[2], x->nb[3], u*x->nb[3]);
                };
                ggml_tensor * y = nullptr;
                for (int64_t u = 0; u < U; ++u) {
                    ggml_tensor * m = U == 1 ? mask : ggml_view_2d(cg, mask, wide(u), nr, mask->nb[1], u*nr*mask->nb[1]);
                    if (!ggml_is_contiguous(m)) {
                        m = ggml_cont(cg, m);
                    }
                    ggml_tensor * f = ggml_flash_attn_ext(cg, user(qs, 2*D, u), user(p[0], 2*D, u), user(p[1], 2*D, u), m, 1.0f/sqrtf((float) D), 0.0f, 0.0f);
                    ggml_prec_set_acc(f, GGML_PREC_F32);
                    ggml_flash_attn_ext_set_sj_kvarn(f, body, U == 1 ? desc : ggml_view_1d(cg, desc, n_dd, u*desc->nb[1]), 4, 4, (int32_t) wide(u));
                    if (packed) {
                        ggml_flash_attn_ext_set_inksj(f);
                        if (U == 1) {
                            ggml_flash_attn_ext_set_ink_sj_d128(f);
                            ggml_flash_attn_ext_set_ink_sj_d128_basis128(f);
                        }
                    } else {
                        ggml_flash_attn_ext_set_sj_half(f, side);
                        if (side) {
                            ggml_flash_attn_ext_set_sj_half_follower(f);
                        }
                    }
                    ggml_build_forward_expand(gf, f);
                    y = y ? ggml_concat(cg, y, f, 3) : f;
                }
                y = ggml_reshape_2d(cg, ggml_turbo_wht(cg, y, 1, 128, nullptr), 2*D*n, T);
                y = ggml_reshape_4d(cg, y, 2*D, n/P, P, T);
                cat = cat ? ggml_concat(cg, cat, y, 1) : y;
            }
            ggml_tensor * out = ggml_reshape_2d(cg, cat, 2*D*H, T);
            ggml_tensor * oe  = ggml_view_4d(cg, out, D, g, P, T, 2*D*F, 4*g*D*F, 2*H*D*F, 0);
            ggml_tensor * oo  = ggml_view_4d(cg, out, D, g, P, T, 2*D*F, 4*g*D*F, 2*H*D*F, (2*g*D + D)*F);
            ggml_tensor * y   = ggml_reshape_2d(cg, ggml_concat(cg, oe, oo, 1), D*H, T);
            ggml_build_forward_expand(gf, y);
            outs = { y };
            if (c.gate != GGML_TYPE_COUNT) {
                ggml_tensor * o = ggml_mul_mat(cg, weight("wo", D*H, 1024), y);
                ggml_build_forward_expand(gf, o);
                if (prompt_act(c)) { // the product alone reads the attention
                    outs = { o };
                } else {
                    outs.push_back(o);
                }
            }
        }
    } else {
        const int64_t D = c.head ? c.head : 128, H = c.K/D, G = H/4, ffn = c.rows;
        const bool    sj = c.cache != GGML_TYPE_COUNT, attn = c.head && !sj;
        const int64_t cells = attn ? 512 : 16;
        ggml_tensor * r0 = vec("r0", c.K, 1.0f);
        ggml_tensor * o  = ggml_mul_mat(cg, weight("wo", c.K, c.K), vec("a", c.K, 1.0f));
        if (c.bias) { // two ADDs behind the product
            o = ggml_add(cg, o, vec("bo", c.K, 0.5f));
        }
        o = ggml_add(cg, o, r0);
        ggml_tensor * n1 = ggml_mul(cg, ggml_rms_norm(cg, o, 1e-6f), vec("g1", c.K, 0.2f, 1.0f));
        ggml_tensor * up = ggml_mul_mat(cg, weight("up", c.K, ffn), n1);
        ggml_tensor * gt = ggml_mul_mat(cg, weight("gate", c.K, ffn), n1);
        ggml_tensor * gl = ggml_swiglu_split(cg, gt, up);
        ggml_tensor * dn = ggml_add(cg, ggml_mul_mat(cg, weight("down", ffn, c.K), gl), o);
        ggml_tensor * n2 = ggml_mul(cg, ggml_rms_norm(cg, dn, 1e-6f), vec("g2", c.K, 0.2f, 1.0f));
        ggml_build_forward_expand(gf, n2);
        const int64_t rows[3] = { D*H, D*G, D*G };
        const char *  nm[3]   = { "wq", "wk", "wv" };
        const char *  bn[3]   = { "bq", "bk", "bv" };
        ggml_tensor * p[3];
        for (int i = 0; i < 3; ++i) {
            p[i] = ggml_mul_mat(cg, weight(nm[i], c.K, rows[i]), n2);
            if (c.bias) {
                p[i] = ggml_add(cg, p[i], vec(bn[i], rows[i], 0.5f));
            }
            ggml_build_forward_expand(gf, p[i]);
        }
        ggml_tensor * pos = ggml_new_tensor_1d(cw, GGML_TYPE_I32, 1);
        const int32_t pv = 1234;
        inits.push_back({ pos, std::vector<char>((const char *) &pv, (const char *) (&pv + 1)) });
        ggml_tensor * idx = ggml_new_tensor_1d(cw, GGML_TYPE_I64, 1);
        const int64_t iv = 5;
        inits.push_back({ idx, std::vector<char>((const char *) &iv, (const char *) (&iv + 1)) });
        ggml_tensor * h[2] = { ggml_reshape_3d(cg, p[0], D, H, 1), ggml_reshape_3d(cg, p[1], D, G, 1) };
        for (int i = 0; i < 2 && c.head; ++i) {
            h[i] = ggml_mul(cg, ggml_rms_norm(cg, h[i], 1e-6f), vec(i == 0 ? "gq" : "gk", D, 0.2f, 1.0f));
        }
        const auto rot = [&](ggml_tensor * t) { // no rotation: the launch has to end behind the norms
            return c.rope < 0 ? ggml_scale(cg, t, 0.5f) : ggml_rope_ext(cg, t, pos, nullptr, D, c.rope, 32768, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        };
        ggml_tensor * q = rot(h[0]);
        ggml_tensor * k = rot(h[1]);
        ggml_build_forward_expand(gf, q);
        if (sj) { // as llm_graph_context::build_attn: the rotated V ahead of K, then both writes; pairs of heads
            p[2] = ggml_turbo_wht(cg, ggml_reshape_3d(cg, p[2], 2*D, G/2, 1), 0, 128, nullptr);
            ggml_build_forward_expand(gf, p[2]);
            k = ggml_turbo_wht(cg, ggml_reshape_3d(cg, k, 2*D, G/2, 1), 0, 128, nullptr);
            ggml_build_forward_expand(gf, k);
        }
        ggml_tensor * at[2];
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * cache = ggml_new_tensor_2d(cw, sj ? (exact ? GGML_TYPE_F32 : c.cache) : GGML_TYPE_F16, D*G, cells);
            std::vector<char> init(ggml_nbytes(cache), 0);
            if (attn) {
                const auto & v = gen(l, i == 0 ? "ck" : "cv", D*G*cells, ++seed, 1.0f);
                ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t *) init.data(), v.size());
            }
            inits.push_back({ cache, std::move(init) });
            kv.push_back(cache);
            ggml_build_forward_expand(gf, ggml_set_rows(cg, cache, ggml_reshape_2d(cg, i == 0 ? k : p[2], D*G, 1), idx));
            at[i] = ggml_permute(cg, ggml_reshape_3d(cg, cache, D, G, cells), 0, 2, 1, 3);
        }
        if (attn) { // the attention applies the norm of Q
            std::vector<ggml_fp16_t> mh(cells, ggml_fp32_to_fp16(0.0f));
            ggml_tensor * m = ggml_new_tensor_2d(cw, GGML_TYPE_F16, cells, 1);
            inits.push_back({ m, std::vector<char>((const char *) mh.data(), (const char *) (mh.data() + cells)) });
            ggml_tensor * y = ggml_flash_attn_ext(cg, ggml_permute(cg, q, 0, 2, 1, 3), at[0], at[1], m, 1.0f/sqrtf((float) D), 0.0f, 0.0f);
            ggml_prec_set_acc(y, GGML_PREC_F32);
            ggml_build_forward_expand(gf, y);
            outs = { o, dn, y };
        } else {
            outs = { o, dn, q };
        }
    }
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, backend);
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto & i : inits) {
        ggml_backend_tensor_set(i.t, i.data.data(), 0, i.data.size());
    }
    ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, backend);
    // products on one row share a launch only after the backend has reordered the graph, which is the scheduler's call
    const bool           order = c.kind == "rows" || c.kind == "eqkv";
    ggml_backend_t       host  = order && !ggml_backend_is_cpu(backend) ? ggml_backend_cpu_init() : nullptr;
    ggml_backend_t       both[2] = { backend, host };
    ggml_backend_sched_t sched = host ? ggml_backend_sched_new(both, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false) : nullptr;
    // without its own launch, a latent KV head with a V beside K and not 4n query heads is left to the CPU: zeros stand for that path
    const bool skip = c.kind == "mla" && !ggml_backend_supports_op(backend, outs[0]);
    if (skip && getenv("GGML_CUDA_AMP_ATTN_MLA") && atoi(getenv("GGML_CUDA_AMP_ATTN_MLA")) != 0) {
        fprintf(stderr, "the launch for a latent KV head does not take its case\n");
        exit(3);
    }
    if (skip) {
        ggml_backend_buffer_clear(bg, 0);
    }
    // twice: the second run replays a captured CUDA graph where those are used
    for (int rep = 0; !skip && rep < (c.tier ? c.tier % 10 : 3); ++rep) {
        if ((sched ? ggml_backend_sched_graph_compute(sched, gf) : ggml_backend_graph_compute(backend, gf)) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "graph compute failed\n");
            exit(3);
        }
    }
    std::vector<std::vector<float>> res;
    for (ggml_tensor * t : outs) {
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        res.push_back(std::move(v));
    }
    for (ggml_tensor * t : kv) {
        std::vector<char> h(ggml_nbytes(t));
        ggml_backend_tensor_get(t, h.data(), 0, h.size());
        std::vector<float> v(ggml_nelements(t));
        if (t->type == GGML_TYPE_F32) {
            memcpy(v.data(), h.data(), h.size());
        } else {
            ggml_get_type_traits(t->type)->to_float(h.data(), v.data(), v.size());
        }
        res.push_back(std::move(v));
    }
    if (sched) {
        ggml_backend_sched_free(sched);
        ggml_backend_free(host);
    }
    if (bg) {
        ggml_backend_buffer_free(bg);
    }
    ggml_backend_buffer_free(bw);
    ggml_free(cg);
    ggml_free(cw);
    return res;
}

// launches a case of a kind must have used, by the engage lines
enum : int64_t { SEEN_ROTATION = 1, SEEN_EXPERT_SUM = 2, SEEN_HEADS = 4, SEEN_EXPERT_MAP = 8, SEEN_SJ = 16, SEEN_KVQ = 32, SEEN_SJ_PROMPT = 64, SEEN_FA_ACT = 128, SEEN_PAIR = 256, SEEN_PAIR_MOE = 512, SEEN_SJ_ROWS = 1024, SEEN_NORM_Q8 = 2048, SEEN_SJ_WIDE = 4096, SEEN_GATED = 8192, SEEN_SJ_ROWS_WIDE = 16384, SEEN_NORM_POST = 32768, SEEN_SJ_MANY = 65536, SEEN_SJ_PAIRS = 131072, SEEN_SJ_ROWS_FEW = 262144, SEEN_SJ_FUSED = 524288, SEEN_FA_FEW = 1048576, SEEN_FA_FEW_SJ = 2097152, SEEN_MM_IQ4 = 4194304, SEEN_MT_GROUP = 8388608, SEEN_FA_REC = 16777216, SEEN_MTN = 33554432, SEEN_MTN_GROUP = 67108864, SEEN_SUM_NORM = 134217728, SEEN_SJ_ROWS_Q = 268435456, SEEN_MTN_WIDE = 536870912, SEEN_SJ_TIER = 1073741824, SEEN_SJ_USERS = 2147483648, SEEN_ATTN16 = 4294967296, SEEN_HALVES = 8589934592, SEEN_HALVES_PROMPT = 17179869184, SEEN_WINDOW = 34359738368,
    SEEN_USERS = 68719476736, SEEN_SJ_ROWS_WIDE_Q = SEEN_USERS << 18, SEEN_QKV_F32 = SEEN_USERS << 19 }; // this and the 26 bits behind it: 9 for the launches of each family that joins users, one per number of users
using seen_t = unsigned __int128;
static constexpr seen_t SEEN_ATTN_WIDE = (seen_t) 1 << 64, SEEN_ATTN_MLA = (seen_t) 1 << 65, SEEN_MLA_FRONT = (seen_t) 1 << 66, SEEN_MLA_BACK = (seen_t) 1 << 67,
    SEEN_Q8V = (seen_t) 1 << 68, SEEN_Q8V_GLU = (seen_t) 1 << 69, SEEN_MQ8_GROUP = (seen_t) 1 << 70, SEEN_GLU_ON_X = (seen_t) 1 << 71, SEEN_NORM_F16 = (seen_t) 1 << 72, SEEN_NORM_HALVES = (seen_t) 1 << 73, SEEN_NORM_FACTOR = (seen_t) 1 << 74, SEEN_NORMS = (seen_t) 1 << 75, SEEN_ME_IQ = (seen_t) 1 << 76, SEEN_MX_IQ = (seen_t) 1 << 77,
    SEEN_ORDER_Q8 = (seen_t) 1 << 79, SEEN_ATTN_WIDE_Q8 = (seen_t) 1 << 80, SEEN_MQ8N = (seen_t) 1 << 83, SEEN_MQ8N_GROUP = (seen_t) 1 << 84,
    SEEN_MLA_FRONT_LATE = (seen_t) 1 << 85, SEEN_MLA_BACK_LATE = (seen_t) 1 << 86;
// products of one activation in a launch that knows nothing of what follows them
static constexpr seen_t SEEN_ALONE = (seen_t) 1 << 90, SEEN_ALONE_Q8 = (seen_t) 1 << 91,
    SEEN_MEW = (seen_t) 1 << 92, SEEN_MEW_SUM = (seen_t) 1 << 93, SEEN_MT_IQ4 = (seen_t) 1 << 94, SEEN_MT_IQ4_GLU = (seen_t) 1 << 95, SEEN_MT_IQ4_GROUP = (seen_t) 1 << 96, SEEN_MTN_IQ4 = (seen_t) 1 << 97, SEEN_MTN_IQ4_GROUP = (seen_t) 1 << 98;
// the gate of a per-layer embedding, Q8_0 and F32 weights, with the norm in front and without it
static constexpr seen_t SEEN_PLE_GATE = (seen_t) 1 << 100, SEEN_PLE_NORM = (seen_t) 1 << 101, SEEN_PLE_F32 = (seen_t) 1 << 102, SEEN_PLE_F32_GATE = (seen_t) 1 << 103;
// a prompt on a cache of which the card holds a part
static constexpr seen_t SEEN_SJ_GATHER = (seen_t) 1 << 104;
static int64_t users_bit(const int family, const int n) {
    return SEEN_USERS << (family < 3 ? 9*family + n : n == 2 ? 0 : n == 3 ? 1 : 9); // the fourth family: the bits of 0 and 1 users of the others
}
static int64_t seen_users(const char * text) {
    const char * at = strstr(text, " user(s)");
    const int family = strstr(text, "[AMP_SJ]") ? 0 : strstr(text, "[AMP_SJ_WIDE]") ? 1 : strstr(text, "[AMP_SJ_MANY_USERS]") ? strstr(text, "-wide heads in one") ? 3 : 2 : -1;
    const int n = at == nullptr ? 0 : at[-1] - '0';
    return family < 0 || n < 2 || (family == 3 && n > 4) ? 0 : users_bit(family, n);
}
static int     g_engaged = 0;
static seen_t  g_seen    = 0;
static void log_cb(ggml_log_level level, const char * text, void *) {
    if (strstr(text, "[LINATTN-FUSE6]")) { // not counted as engaged: the old path may use it
        bool other = false; // types without a kernel of this path by default
        for (const char * type : { "(q8_0 +", "(q4_1 +", "(q5_0 +", "(q5_1 +" }) {
            other = other || strstr(text, type) != nullptr;
        }
        // Q8_0 without a bias stays there for one and two rows, and where a row is no multiple of 256 values
        const char * k = strstr(text, " K="), * t = strstr(text, " T=");
        const bool few = k == nullptr || t == nullptr || atoi(t + 3) < 3 || atoi(k + 3) % 256 != 0;
        g_seen |= !other ? SEEN_ALONE : strstr(text, "(q8_0 +") && !few ? SEEN_ALONE_Q8 : (seen_t) 0;
        fputs(text, stderr);
        return;
    }
    if (strstr(text, "[AMP_PLE]")) {
        const bool f32 = strstr(text, ", f32,") != nullptr, norm = strstr(text, "norm, residual") != nullptr;
        g_seen |= f32 ? (norm ? SEEN_PLE_F32 : SEEN_PLE_F32_GATE) : norm ? SEEN_PLE_NORM : SEEN_PLE_GATE;
    }
    if (strstr(text, "[AMP_M") || strstr(text, "[AMP_ORDER_Q8]") || strstr(text, "[AMP_ATTN_WIDE]") || strstr(text, "[AMP_ATTN_MLA]") || strstr(text, "[AMP_Q8V]") || strstr(text, "[FATTN_WINDOW]") || strstr(text, "[AMP_HALVES]") || strstr(text, "[AMP_SJP_FUSE]") || strstr(text, "[AMP_FA_FEW]") || strstr(text, "[AMP_FA_REC]") || strstr(text, "[AMP_GATED]") || strstr(text, "[AMP_SJP_WIDE]") || strstr(text, "[AMP_NORM]") || strstr(text, "[AMP_PLE]") || strstr(text, "[AMP_QKV_F32]") || strstr(text, "[AMP_SUM_NORM]") || strstr(text, "[AMP_SJP_ROWS_Q]") || strstr(text, "[AMP_ATTN]") || strstr(text, "[AMP_FA]") || strstr(text, "[AMP_FA_ACT]") || strstr(text, "[AMP_Q8S]") || strstr(text, "[AMP_QKP]") || strstr(text, "[AMP_IDS]") || strstr(text, "[AMP_SJ]") || strstr(text, "[AMP_SJ_WIDE]") || strstr(text, "[AMP_SJ_MANY]") || strstr(text, "[AMP_SJ_MANY_USERS]") || strstr(text, "[AMP_SJ_TIER]") || strstr(text, "[AMP_SJ_GATHER]") || strstr(text, "[AMP_SJP]") || strstr(text, "[PREFILL_NORM_Q8]") || strstr(text, "[AMP_SJP_ROWS]") || strstr(text, "[FATTN_Q8_")) {
        ++g_engaged;
        g_seen |= (strstr(text, "[AMP_NORM]") && strstr(text, "F16 activation") ? SEEN_NORM_F16 : 0) | (strstr(text, "[AMP_NORM]") && strstr(text, "two halves") ? SEEN_NORM_HALVES : 0) |
            (strstr(text, "[AMP_NORM]") && strstr(text, "factor") ? SEEN_NORM_FACTOR : 0) | (strstr(text, "[AMP_NORM]") && strstr(text, "norms of one row") ? SEEN_NORMS : 0) | (strstr(text, "[AMP_MQ8_GROUP]") ? SEEN_MQ8_GROUP : 0) | (strstr(text, "[AMP_ME_IQ]") ? SEEN_ME_IQ : 0) | (strstr(text, "[AMP_MTN_IQ4]") ? strstr(text, "mat-muls") ? SEEN_MTN_IQ4_GROUP : SEEN_MTN_IQ4 : 0) | (strstr(text, "[AMP_MT_IQ4]") ? strstr(text, "GLU") ? SEEN_MT_IQ4_GLU : strstr(text, "group") ? SEEN_MT_IQ4_GROUP : SEEN_MT_IQ4 : 0) | (strstr(text, "[AMP_MEW]") ? strstr(text, "weighted sum") ? SEEN_MEW_SUM : SEEN_MEW : 0) | (strstr(text, "[AMP_MQ8N]") ? strstr(text, "in one launch") ? SEEN_MQ8N_GROUP : SEEN_MQ8N : 0) | (strstr(text, "[AMP_MX_IQ]") ? SEEN_MX_IQ : 0) |
            (strstr(text, "[AMP_ORDER_Q8]") ? SEEN_ORDER_Q8 : 0) | (strstr(text, "[AMP_MT_GLU]") ? SEEN_GLU_ON_X : 0) | (strstr(text, "[AMP_Q8V]") ? strstr(text, "GLU of") ? SEEN_Q8V_GLU : SEEN_Q8V : 0) | (strstr(text, "[AMP_ATTN_MLA]") ? SEEN_ATTN_MLA : 0) | (strstr(text, "in one launch behind the product of the latent K") ? SEEN_MLA_FRONT_LATE : strstr(text, "[AMP_MLA_FRONT] Q and") ? SEEN_MLA_FRONT : 0) | (strstr(text, "[AMP_MLA_BACK] per") ? strstr(text, "behind the generic") ? SEEN_MLA_BACK_LATE : SEEN_MLA_BACK : 0) | (strstr(text, "[AMP_QKV_F32]") ? SEEN_QKV_F32 : 0) | (strstr(text, "[AMP_ATTN_WIDE]") ? strstr(text, "on a q8_0 cache") ? SEEN_ATTN_WIDE_Q8 : SEEN_ATTN_WIDE : (seen_t) 0) | (strstr(text, "[FATTN_WINDOW]") ? SEEN_WINDOW : 0) | (strstr(text, "weighted sum") ? SEEN_EXPERT_SUM : 0) | (strstr(text, "[AMP_SJP_FUSE]") ? strstr(text, "its queries") ? SEEN_SJ_FUSED | SEEN_SJ_PROMPT : SEEN_SJ_FUSED : 0) | (strstr(text, "[AMP_MM_IQ4]") ? SEEN_MM_IQ4 : 0) | (strstr(text, "[AMP_MT_GROUP]") ? SEEN_MT_GROUP : 0) | (strstr(text, "[AMP_FA_REC]") ? SEEN_FA_REC : 0) | (strstr(text, "[AMP_SUM_NORM]") ? SEEN_SUM_NORM : 0) | (strstr(text, "of 33 or more rows") ? SEEN_MTN_WIDE : 0) | (strstr(text, "[AMP_SJP_ROWS_Q]") ? SEEN_SJ_ROWS_Q : 0) | (strstr(text, "[AMP_MTN]") ? strstr(text, "mat-muls") ? SEEN_MTN_GROUP : SEEN_MTN : 0) | (strstr(text, "[AMP_FA_FEW]") ? strstr(text, "on an SJ-KVaRN cache") ? SEEN_FA_FEW_SJ : SEEN_FA_FEW : 0) | (strstr(text, "with rotation and cache write") ? SEEN_ROTATION : 0) |
                  (strstr(text, "[AMP_QKP]") ? SEEN_HEADS : 0) | (strstr(text, "[AMP_IDS]") ? SEEN_EXPERT_MAP : 0) |
                  (strstr(text, "[AMP_HALVES]") ? strstr(text, "prompt") ? SEEN_HALVES_PROMPT : SEEN_HALVES : 0) | (strstr(text, "[AMP_SJ_TIER]") ? SEEN_SJ_TIER : 0) | (strstr(text, "[AMP_SJ_GATHER]") ? SEEN_SJ_GATHER : (seen_t) 0) | (strstr(text, "[AMP_SJ_MANY_USERS]") ? SEEN_SJ_USERS : 0) | (strstr(text, "[AMP_ATTN] 9 to 16 query heads") ? SEEN_ATTN16 : 0) | (strstr(text, "[AMP_SJ]") ? SEEN_SJ : 0) | (strstr(text, "[AMP_SJ_WIDE]") ? SEEN_SJ_WIDE : 0) | seen_users(text) | (strstr(text, "[AMP_SJ_MANY]") ? strstr(text, "cache of 128-wide") ? SEEN_SJ_PAIRS : SEEN_SJ_MANY : 0) | (strstr(text, "[AMP_SJP_WIDE] queries") ? SEEN_SJ_ROWS_WIDE_Q : strstr(text, "[AMP_SJP_WIDE] keys and values") ? SEEN_SJ_ROWS_WIDE : 0) | (strstr(text, "[AMP_NORM] norm behind a layer") ? SEEN_NORM_POST : 0) | (strstr(text, "[AMP_GATED]") && strstr(text, "8-bit rows") ? SEEN_GATED : 0) | (strstr(text, "[AMP_SJP]") ? SEEN_SJ_PROMPT : 0) | (strstr(text, "[FATTN_Q8_TC]") ? SEEN_KVQ : 0) | (strstr(text, "[PREFILL_NORM_Q8]") ? SEEN_NORM_Q8 : 0) | (strstr(text, "[AMP_FA_ACT]") ? SEEN_FA_ACT : 0) | (strstr(text, "[AMP_MM_PAIR]") ? SEEN_PAIR : 0) | (strstr(text, "[AMP_MX_PAIR]") ? SEEN_PAIR_MOE : 0) | (strstr(text, "[AMP_SJP_ROWS]") ? strstr(text, ", a prompt") ? SEEN_SJ_ROWS : strstr(text, "keys and values") ? SEEN_SJ_ROWS_FEW : 0 : 0);
        fputs(text, stderr);
    } else if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static ggml_backend_dev_t gpu() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && strncmp(ggml_backend_dev_name(d), "CUDA", 4) == 0) {
            return d;
        }
    }
    return nullptr;
}

static bool g_order_q8 = false; // argument "order-q8"

// all cases in a forked child; results come back through a file
static pid_t child(const char * amp, const char * path) {
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        if (amp) {
            setenv("GGML_CUDA_AMP_MV", amp, 1);
            setenv("GGML_CUDA_AMP_MT", amp, 1);
            setenv("GGML_CUDA_AMP_MM", amp, 1);
            setenv("GGML_CUDA_AMP_MM_PAIR", amp, 1);
            setenv("GGML_CUDA_PREFILL_NORM_Q8_ONLY", amp, 1);
            setenv("GGML_CUDA_AMP_ATTN", amp, 1);
            setenv("GGML_CUDA_AMP_FA", amp, 1);
            setenv("GGML_CUDA_AMP_FA_ACT", amp, 1);
            setenv("GGML_CUDA_AMP_Q8S", amp, 1);
            setenv("GGML_CUDA_AMP_MQ8", amp, 1);
            setenv("GGML_CUDA_AMP_ME", amp, 1);
            setenv("GGML_CUDA_AMP_MX", amp, 1);
            setenv("GGML_CUDA_ROUTERT_V2", amp, 1);
            setenv("GGML_CUDA_NARROW_MMVF", amp, 1);
            setenv("GGML_CUDA_AMP_QKP", amp, 1);
            setenv("GGML_CUDA_AMP_IDS", amp, 1);
            setenv("GGML_CUDA_AMP_SJ", amp, 1);
            setenv("GGML_CUDA_AMP_MTN", "0", 1);
            setenv("GGML_CUDA_FATTN_Q8_TC", amp, 1);
            // the caller may have set them for the other child
            for (const char * e : { "GGML_CUDA_AMP_Q8V", "GGML_CUDA_AMP_MEW", "GGML_CUDA_AMP_MT_IQ4", "GGML_CUDA_AMP_ME_IQ", "GGML_CUDA_AMP_MQ8N", "GGML_CUDA_AMP_MX_IQ", "GGML_CUDA_AMP_ATTN_MLA", "GGML_CUDA_AMP_ATTN_WIDE", "GGML_CUDA_AMP_MLA_BACK", "GGML_CUDA_AMP_MLA_FRONT", "GGML_CUDA_AMP_NORM", "GGML_CUDA_AMP_PLE", "GGML_CUDA_AMP_QKV_F32",
                    "GGML_CUDA_FATTN_WINDOW", "GGML_CUDA_AMP_RMS", "GGML_CUDA_AMP_MQ8_GROUP", "GGML_CUDA_ROUTER_AHEAD" }) {
                setenv(e, amp, 1);
            }
        } else {
            setenv("GGML_CUDA_AMP_MM_PAIR", "3", 0); // not on by default
            setenv("GGML_CUDA_AMP_MX_F16", "3", 0);
            setenv("GGML_CUDA_AMP_MM_IQ4", "1", 0);
            setenv("GGML_CUDA_AMP_MT_GROUP", "1", 0);
            setenv("GGML_CUDA_AMP_FA_ACT", "1", 0);
            setenv("GGML_CUDA_AMP_QKN", "1", 0);
            setenv("GGML_CUDA_AMP_SJP_ROWS", "7", 0);
            setenv("GGML_CUDA_AMP_SUM_NORM", "1", 0);
            setenv("GGML_CUDA_AMP_MTN", "59", 0); // with 4 as well it takes the small prompts of amp-mm.cu and amp-mmg.cu
            setenv("GGML_CUDA_AMP_SJP_FUSE", "2", 0);
            setenv("GGML_CUDA_AMP_FA_FEW", "4", 0);
            setenv("GGML_CUDA_AMP_FA_REC", "7", 0);
            setenv("GGML_CUDA_AMP_SJP_FEW", "22", 0);
            setenv("GGML_CUDA_AMP_SJP_FROM", "9", 0);
            setenv("GGML_CUDA_AMP_SJ_WIDE", "63", 0);
            setenv("GGML_CUDA_AMP_SJ_TIER", "7", 0);
            setenv("GGML_CUDA_AMP_SJ_MANY_USERS", "1", 0);
            setenv("GGML_CUDA_AMP_ATTN_ROWS", "16", 0);
            setenv("GGML_CUDA_AMP_N32", "7", 0);
            setenv("GGML_CUDA_AMP_HALVES", "3", 0);
            setenv("GGML_CUDA_AMP_GATED", "1", 0);
            setenv("GGML_CUDA_AMP_SJP_WIDE", "3", 0);
            setenv("GGML_CUDA_AMP_NORM", "62", 0);
            setenv("GGML_CUDA_AMP_PLE", "15", 0);
            setenv("GGML_CUDA_AMP_QKV_F32", "1", 0);
            setenv("GGML_CUDA_PREFILL_NORM_Q8_ONLY", "1", 0);
            setenv("GGML_CUDA_FATTN_WINDOW", "1", 0);
            setenv("GGML_CUDA_AMP_ATTN_WIDE", "7", 0);
            setenv("GGML_CUDA_AMP_ATTN_MLA", "1", 0);
            setenv("GGML_CUDA_AMP_MLA_FRONT", "1", 0);
            setenv("GGML_CUDA_AMP_MLA_BACK", "1", 0);
            setenv("GGML_CUDA_AMP_Q8V", "7", 0);
            setenv("GGML_CUDA_AMP_MQ8_GROUP", "1", 0);
            setenv("GGML_CUDA_AMP_MQ8N", "3", 0);
            setenv("GGML_CUDA_AMP_ME_IQ", "3", 0);
            setenv("GGML_CUDA_AMP_MEW", "3", 0);
            setenv("GGML_CUDA_AMP_MT_IQ4", "8", 0);
            setenv("GGML_CUDA_AMP_MX_IQ", "1", 0);
            setenv("GGML_CUDA_AMP_MT_GLU", "3", 0);
        }
        ggml_log_set(log_cb, nullptr);
        ggml_backend_dev_t dev = gpu();
        if (!dev) {
            _exit(77);
        }
        ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
        FILE * f = fopen(path, "wb");
        for (const test_def & c : cases()) {
            for (const auto & v : run(b, c, false)) {
                fwrite(v.data(), sizeof(float), v.size(), f);
            }
        }
        fwrite(&g_seen, sizeof(g_seen), 1, f);
        fwrite(&g_engaged, sizeof(int), 1, f);
        fclose(f);
        ggml_backend_free(b);
        _exit(0);
    }
    return pid;
}

static bool finish(const pid_t pid, const char * path, int & engaged, seen_t & seen) {
    int st = 0;
    waitpid(pid, &st, 0);
    if (WIFEXITED(st) && WEXITSTATUS(st) == 77) {
        printf("test-amp-mv: no CUDA device, skipped\n");
        exit(0);
    }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        printf("child failed (%d)\n", st);
        return false;
    }
    FILE * f = fopen(path, "rb");
    fseek(f, -(long) (sizeof(seen) + sizeof(engaged)), SEEK_END);
    const bool ok = fread(&seen, sizeof(seen), 1, f) == 1 && fread(&engaged, sizeof(engaged), 1, f) == 1;
    fclose(f);
    return ok;
}

int main(int argc, char ** argv) {
    only.assign(argv + 1, argv + argc);
    if (const auto it = std::find(only.begin(), only.end(), "order-q8"); it != only.end()) { // Q, K and V next to each other for the older launches
        g_order_q8 = true;
        *it = "eqkv";
        setenv("GGML_CUDA_AMP_QKV_F32", "0", 1);
        setenv("GGML_CUDA_AMP_ORDER_Q8", "1", 1);
    }
    const std::string dir = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
    const std::string f0 = dir + "/test-amp-mv-old." + std::to_string(getpid()), f1 = dir + "/test-amp-mv-new." + std::to_string(getpid());
    int e0 = 0, e1 = 0;
    seen_t s0 = 0, s1 = 0;
    // The reference takes longer than the GPU's part. TEST_AMP_MV_MAKE_REF=<file>: only the reference, no GPU; TEST_AMP_MV_REF=<file>: read it from there
    const char * make = getenv("TEST_AMP_MV_MAKE_REF");
    const char * from = getenv("TEST_AMP_MV_REF");
    FILE * rf = make ? fopen(make, "wb") : from ? fopen(from, "rb") : nullptr;
    if ((make || from) && !rf) {
        printf("FAIL: cannot open the reference file %s\n", make ? make : from);
        return 1;
    }
    if (from && !make) { // before the GPU has work: a pipe from a command that failed is empty
        const int first = fgetc(rf);
        if (first == EOF) {
            printf("FAIL: the reference file %s is empty\n", from);
            return 1;
        }
        ungetc(first, rf);
    }
    cpu_set_t cores;
    const int n_cores = sched_getaffinity(0, sizeof(cores), &cores) == 0 ? CPU_COUNT(&cores) : (int) std::thread::hardware_concurrency();
    ggml_backend_t cpu = nullptr;
    const auto start_cpu = [&]() {
        cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, std::max(1, std::min(n_cores, (int) std::thread::hardware_concurrency()/2)));
    };
    // of one case: the exact result, and the error of the CPU's own kernels on the quantized weights
    const auto reference = [&](const test_def & c, std::vector<std::vector<float>> & ref, std::vector<double> & ec) {
        const std::string id = c.kind + " " + std::to_string((int) c.type) + " " + std::to_string((int) c.gate) + " " + std::to_string(c.K) + " " + std::to_string(c.rows) + " " + std::to_string(c.cols) + " " +
            std::to_string(c.head) + " " + std::to_string(c.rope) + " " + std::to_string(c.hkv) + " " + std::to_string(c.r) + " " + std::to_string(c.mask) + " " + std::to_string(c.streams) + " " + std::to_string((int) c.bias) + " " + std::to_string((int) c.cache) + (c.loud ? " loud " + std::to_string(c.loud) : "") + (c.tier ? " tier " + std::to_string(c.tier) : "");
        if (from && !make) {
            int32_t h[2];
            if (fread(h, sizeof(h), 1, rf) != 1 || h[0] != (int32_t) id.size() || h[1] < 0 || h[1] > 64) {
                return false;
            }
            std::string got(id.size(), 0);
            if (fread(&got[0], 1, got.size(), rf) != got.size() || got != id) {
                return false;
            }
            ref.resize(h[1]);
            ec.resize(h[1]);
            for (int i = 0; i < h[1]; ++i) {
                int64_t n = 0;
                if (fread(&n, sizeof(n), 1, rf) != 1 || fread(&ec[i], sizeof(double), 1, rf) != 1 || n < 0 || n > ((int64_t) 1 << 32)) {
                    return false;
                }
                ref[i].resize(n);
                if (fread(ref[i].data(), sizeof(float), n, rf) != (size_t) n) {
                    return false;
                }
            }
            return true;
        }
        ref = run(cpu, c, true);
        const auto cq = run(cpu, c, false);
        ec.assign(ref.size(), 0.0);
        for (size_t i = 0; i < ref.size(); ++i) {
            for (size_t j = 0; j < ref[i].size(); ++j) {
                ec[i] += ((double) cq[i][j] - ref[i][j])*((double) cq[i][j] - ref[i][j]);
            }
        }
        if (make) {
            const int32_t h[2] = { (int32_t) id.size(), (int32_t) ref.size() };
            bool ok = fwrite(h, sizeof(h), 1, rf) == 1 && fwrite(id.data(), 1, id.size(), rf) == id.size();
            for (size_t i = 0; i < ref.size(); ++i) {
                const int64_t n = (int64_t) ref[i].size();
                ok = ok && fwrite(&n, sizeof(n), 1, rf) == 1 && fwrite(&ec[i], sizeof(double), 1, rf) == 1 && fwrite(ref[i].data(), sizeof(float), n, rf) == (size_t) n;
            }
            return ok;
        }
        return true;
    };
    if (make) {
        start_cpu();
        int n = 0;
        for (const test_def & c : cases()) {
            std::vector<std::vector<float>> ref;
            std::vector<double> ec;
            if (!reference(c, ref, ec)) {
                printf("FAIL: cannot write the reference file\n");
                return 1;
            }
            ++n;
        }
        ggml_backend_free(cpu);
        const bool ok = fclose(rf) == 0 && n > 0; // 0 cases: a name on the command line that is no kind
        printf("reference of %d cases written%s\n", n, ok ? "" : " FAIL");
        return ok ? 0 : 1;
    }
    // the GPU children first: the parent must not have touched CUDA before fork
    const pid_t p0 = child("0", f0.c_str()), p1 = child(nullptr, f1.c_str());
    const bool ok0 = finish(p0, f0.c_str(), e0, s0), ok1 = finish(p1, f1.c_str(), e1, s1);
    if (!ok0 || !ok1) {
        return 1;
    }
    FILE * a = fopen(f0.c_str(), "rb");
    FILE * b = fopen(f1.c_str(), "rb");
    if (!from) {
        start_cpu();
    }
    int bad = 0, n = 0, nl = 0;
    double lsum = 0;
    printf("%-6s %-6s %-6s %6s %6s %-6s | NMSE against the exact result: old path   new path   new/old | CPU backend\n", "case", "type", "gate", "K", "rows", "out");
    for (const test_def & c : cases()) {
        std::vector<std::vector<float>> ref;
        std::vector<double> err;
        if (!reference(c, ref, err)) {
            printf("FAIL: the reference file does not belong to these cases (case %d, %s)\n", n, c.kind.c_str());
            return 1;
        }
        const bool heads = c.kind == "heads";
        const bool attention = c.kind == "attn" || c.kind == "mla" || c.kind == "kvq" || c.kind == "sj" || c.kind == "sjw";
        const char * names[5] = { c.kind == "rows" ? "k" : c.kind == "layer" ? "o" : heads ? "q" : "y", c.kind == "rows" ? "v" : attention ? "wo" : heads || c.kind == "qkv" ? "k" : "down", heads || c.kind == "qkv" ? "v" : c.head && c.cache == GGML_TYPE_COUNT ? "attn" : "q", "k", "v" };
        if (c.kind == "rows" && c.mask == 3) {
            names[0] = "q";
            names[1] = "k";
            names[2] = "v";
        }
        for (size_t i = 0; i < ref.size(); ++i) {
            std::vector<float> o(ref[i].size()), w(ref[i].size());
            if (fread(o.data(), sizeof(float), o.size(), a) != o.size() || fread(w.data(), sizeof(float), w.size(), b) != w.size()) {
                printf("FAIL: short result file\n");
                return 1;
            }
            double nr = 0, eo = 0, en = 0;
            for (size_t j = 0; j < o.size(); ++j) {
                const double r = ref[i][j];
                nr += r*r;
                eo += (o[j] - r)*(o[j] - r);
                en += (w[j] - r)*(w[j] - r);
            }
            const double ec = err[i];
            const bool layer = c.kind == "layer" || c.kind == "moe" || c.kind == "mlp" || c.kind == "gated" || c.kind == "post" || c.kind == "ple" || c.kind == "eqkv" || c.kind == "mlaf" || c.kind == "mlab" || (attention && i == 1) || prompt_act(c);
            // several rows of Q8_0 weights: the old path reads the activation as F32, the new one as F16 (the CPU's 8-bit rows give about 1e-5)
            // attention on a Q8_0 cache holds V in F16: where one cell alone is seen, the exact result is that cell, and what is left is its rounding, 4e-8
            // prompts on Q6_K weights: one scale per 32 values instead of 16 (amp-mm2-kernel.cuh) adds up to 1.5e-5, not with GGML_CUDA_AMP_MM8=0 or 1
            static const bool q6 = [] { const char * e = getenv("GGML_CUDA_AMP_MM8"); return !e || !e[0] || (atoi(e) & 2); }();
            // prompts on F16 K and V where the tensor cores add in F16 (cards at half the F32 rate): 4.7e-7 whatever the length; the generic kernel grows from
            // 3e-7 at 256 cells to 7e-6 at 8192
            // prompts of experts on Q4_1 and Q5_1 weights: d*q + m as an 8-bit value with one scale per 32 values, 2.9e-5 a product
            const auto has_min = [](const ggml_type t) { return t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_1; };
            // loud: a query rounded to F16 moves logits of several hundred by about 0.02
            const double slack = c.loud ? 1e-3 : c.kind == "attn" && c.type == GGML_TYPE_F16 && c.cols > 64 ? 2.5e-7 : (c.type == GGML_TYPE_Q8_0 && c.kind == "attn") || c.kind == "kvq" ? 1e-7 : c.type == GGML_TYPE_Q8_0 && c.cols*c.streams > 1 ? 1e-6 :
                q6 && c.kind == "mlp" && (c.type == GGML_TYPE_Q6_K || c.gate == GGML_TYPE_Q6_K) ? 4.8e-5 : // three products
                q6 && c.type == GGML_TYPE_Q6_K && c.kind == "mv" && c.cols > 256 ? 1.6e-5 :
                c.kind == "moe" && c.cols > 256 && has_min(c.type) ? 3e-5 : 1e-12;
            // codebook types have 61 different rows only, so their mean error moves more
            const bool cb = c.type == GGML_TYPE_IQ2_XXS || c.type == GGML_TYPE_IQ2_XS || c.type == GGML_TYPE_IQ2_S || c.type == GGML_TYPE_IQ3_XXS || c.type == GGML_TYPE_IQ3_S;
            // a latent KV head with a V beside K and not 4n query heads: the old path gives zeros (run), so the new one is judged by itself
            const bool alone = c.kind == "mla" && !c.head && c.r % 4 != 0;
            const bool ok = std::isfinite(en) && en <= (alone ? 1e-6*nr : eo*(layer ? (cb ? 2.0 : 1.5) : attention ? 1.25 : cb ? 1.05 : 1.01)) + slack*nr;
            if (layer && eo > 0 && en > 0) {
                lsum += std::log(std::max(en, slack*nr)/std::max(eo, slack*nr)); // below that both are exact but for a rounding
                ++nl;
            }
            bad += !ok;
            ++n;
            const std::string h = attention ? std::to_string(c.hkv) + "x" + std::to_string(c.r) + (c.mask == 3 ? "" : "m" + std::to_string(c.mask)) + (c.cols > 1 ? "t" + std::to_string(c.cols) : "") : c.cols > 1 ? names[i] + ("x" + std::to_string(c.cols)) : names[i];
            printf("%-6s %-6s %-6s %6lld %6lld %-6s | %34.3e %10.3e %9.4f | %10.3e %s\n", c.kind.c_str(), ggml_type_name(c.type),
                    c.gate == GGML_TYPE_COUNT ? "" : ggml_type_name(c.gate), (long long) (heads ? c.head : c.K), (long long) (heads ? c.rope : c.rows),
                    h.c_str(), eo/nr, en/nr, eo > 0 ? en/eo : 0.0, ec/nr, ok ? "" : "FAIL");
        }
    }
    fclose(a);
    fclose(b);
    if (const char * keep = getenv("TEST_AMP_MV_KEEP")) { // the new path's results, to compare two settings bit by bit
        std::error_code ec; // not rename: the two may lie on different file systems
        std::filesystem::copy_file(f1, keep, std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) {
            printf("FAIL: results not kept in %s: %s\n", keep, ec.message().c_str());
            ++bad;
        }
    }
    remove(f0.c_str());
    remove(f1.c_str());
    if (cpu) {
        ggml_backend_free(cpu);
    }
    if (rf) {
        if (from && fgetc(rf) != EOF) {
            printf("FAIL: the reference file holds more cases than were run\n");
            ++bad;
        }
        fclose(rf);
    }
    const double gm = std::exp(lsum/std::max(nl, 1));
    printf("layer outputs: geometric mean of new/old %.4f over %d%s\n", gm, nl, gm > 1.03 ? " FAIL" : "");
    bad += gm > 1.03;
    printf("engage lines: old %d, new %d\n", e0, e1);
    if (e0 != 0) {
        printf("FAIL: the switch did not turn the path off\n");
        ++bad;
    }
    const auto all = cases();
    const auto must = [&](const seen_t flag, const char * what, const auto & of) {
        if (e1 != 0 && !(s1 & flag) && std::any_of(all.begin(), all.end(), of)) {
            printf("FAIL: %s\n", what);
            ++bad;
        }
    };
    const char * mtn = getenv("GGML_CUDA_AMP_MTN");
    const bool   mtn_wide = mtn != nullptr && (atoi(mtn) & 4) != 0;
    const bool   mtn_q4_0 = mtn != nullptr && (atoi(mtn) & 16) != 0;
    const auto   mtn_iq4  = [on = mtn != nullptr && (atoi(mtn) & 32) != 0](const test_def & c) { return on && c.type == GGML_TYPE_IQ4_XS && c.cols > 8 && c.cols <= 32; };
    must(SEEN_MTN_IQ4, "IQ4_XS weights times 9 to 32 rows did not run on the kernel of amp-mtn-iq4.cu", [&](const test_def & c) { return mtn_iq4(c) && c.kind == "mv"; });
    must(SEEN_MTN_IQ4_GROUP, "several mat-muls of IQ4_XS weights and 9 to 32 rows did not run in one launch", [&](const test_def & c) { return mtn_iq4(c) && c.kind == "qkv"; });
    must(SEEN_EXPERT_SUM, "the experts' down projection and their weighted sum did not run in one launch", [](const test_def & c) { return c.kind == "moe" && c.cols <= 8; });
    must(SEEN_ME_IQ, "the selected experts with weights of 2 to 4 bits did not run on the kernels of amp-me-iq.cu", [](const test_def & c) { return c.kind == "moe" && c.cols <= 8 && (c.type == GGML_TYPE_IQ3_S || c.type == GGML_TYPE_IQ4_XS); });
    // which of the two lines comes depends on where the sum lies: over its own weights or ids the down projection stays alone
    const auto iq4 = [](const test_def & c) { return c.type == GGML_TYPE_IQ4_XS && c.cols >= 2 && c.cols <= 8; };
    must(SEEN_MT_IQ4, "IQ4_XS weights times 2 to 8 rows did not run on the kernel of amp-mt-iq4.cu", [&](const test_def & c) { return iq4(c) && c.kind == "mv"; });
    must(SEEN_MT_IQ4_GLU, "gate, up and GLU of IQ4_XS weights and 2 to 8 rows did not run in one launch", [&](const test_def & c) { return iq4(c) && c.kind == "glu"; });
    must(SEEN_MT_IQ4_GROUP, "Q, K and V in IQ4_XS of 2 to 8 rows did not run in one launch", [&](const test_def & c) { return iq4(c) && c.kind == "qkv"; });
    must(SEEN_MEW | SEEN_MEW_SUM, "the experts of 9 to 32 tokens did not run on the kernels of amp-mew.cu", [](const test_def & c) { return c.kind == "moe" && c.cols >= 9 && c.cols <= 32; });
    must(SEEN_MEW_SUM, "the down projection of 9 to 32 tokens and the weighted sum did not run in one launch", [](const test_def & c) { return c.kind == "moe" && c.cols >= 9 && c.cols <= 32; });
    must(SEEN_MX_IQ, "the experts of a prompt with IQ4_XS or IQ3_S weights did not run on the tile kernels", [](const test_def & c) { return c.kind == "moe" && c.cols >= 1024 && (c.type == GGML_TYPE_IQ3_S || c.type == GGML_TYPE_IQ4_XS); });
    must(SEEN_ROTATION, "Q, K and V did not run in one launch with the rotation and the cache write", [](const test_def & c) { return c.kind == "layer"; });
    must(SEEN_MT_GROUP, "Q, K and V of a few rows did not run in one launch", [](const test_def & c) { return c.kind == "qkv" && c.cols <= 8; });
    must(SEEN_MTN_GROUP, "Q, K and V of 9 to 32 rows did not run in one launch", [&](const test_def & c) { return c.kind == "qkv" && c.cols > 8 && c.gate == GGML_TYPE_COUNT && (mtn_q4_0 || c.type != GGML_TYPE_Q4_0) && c.type != GGML_TYPE_IQ4_XS; });
    must(SEEN_SJ_ROWS_Q, "queries of a few tokens did not go into the launch of their keys and values", [](const test_def & c) { return c.kind == "rows" && c.hkv != 256 && c.mask == 3; });
    must(SEEN_MTN_WIDE, "no mat-mul of more than 32 rows ran on the kernel for few rows", [&](const test_def & c) { return mtn_wide && c.kind == "mv" && c.cols > 32 && c.cols <= 48 && (c.type == GGML_TYPE_Q4_K || c.type == GGML_TYPE_Q5_K || c.type == GGML_TYPE_Q6_K); });
    must(SEEN_SUM_NORM, "the sum with the residual did not run in the launch of the norm behind it", [](const test_def & c) { return c.kind == "mlp" && c.bias && c.cols <= 8; });
    must(SEEN_MTN, "no mat-mul of 9 to 32 rows ran on the kernel for them", [&](const test_def & c) { return (c.kind == "mv" || c.kind == "mlp") && c.cols > 8 && c.cols <= 32 && (c.type == GGML_TYPE_Q4_K || c.type == GGML_TYPE_Q5_K || c.type == GGML_TYPE_Q6_K || (mtn_q4_0 && c.type == GGML_TYPE_Q4_0)); });
    must(SEEN_MM_IQ4, "no prompt mat-mul of IQ4_XS or IQ4_NL ran on the two-group kernel", [](const test_def & c) { return c.kind == "mv" && c.cols > 256 && (c.type == GGML_TYPE_IQ4_XS || c.type == GGML_TYPE_IQ4_NL); });
    must(SEEN_HEADS, "a prompt's Q and K did not run in one launch", [](const test_def & c) { return c.kind == "heads"; });
    must(SEEN_SJ, "a decode step on an SJ-KVaRN cache did not run in one launch", [](const test_def & c) { return c.kind == "sj" && c.cols <= 8 && c.streams == 1; });
    must(SEEN_SJ_TIER, "a decode step on an SJ-KVaRN cache of which the card holds a part did not run in one launch", [](const test_def & c) { return c.tier != 0 && c.cols <= 8; });
    must(SEEN_SJ_GATHER, "no prompt on an SJ-KVaRN cache of which the card holds a part took its cells from the card", [](const test_def & c) { return c.tier != 0 && c.cols >= 33; });
    must(SEEN_SJ_WIDE, "a decode step on an SJ-KVaRN cache of 256-wide heads did not run in one launch", [](const test_def & c) { return c.kind == "sjw" && c.cols == 1 && c.r <= 8; });
    // the nodes of several users stand in the graph as llama-graph.cpp puts them: all attentions, then the joins. A match that misses this order costs a launch
    // per user, and the results are right all the same
    for (int n = 2; n <= 4; ++n) {
        char what[160];
        snprintf(what, sizeof(what), "a decode step of %d users on SJ-KVaRN caches was not joined in one launch", n);
        must(users_bit(0, n), what, [&](const test_def & c) { return c.kind == "sj"  && c.cols == 1 && c.streams == n && c.r <= 8 && c.type == GGML_TYPE_Q8_0; });
        must(users_bit(1, n), what, [&](const test_def & c) { return c.kind == "sjw" && c.cols == 1 && c.streams == n && c.r <= 8 && c.type == GGML_TYPE_Q8_0; });
        must(users_bit(3, n), what, [&](const test_def & c) { return c.kind == "sjw" && c.cols == 1 && c.streams == n && c.r > 8 && c.r <= 16 && c.type == GGML_TYPE_Q8_0; });
        must(users_bit(2, n), what, [&](const test_def & c) { return c.kind == "sj"  && c.cols <= 8 && c.streams == n && c.r*c.cols > 8 && c.r*c.cols <= 128 && c.type == GGML_TYPE_Q8_0; });
    }
    must(SEEN_SJ_MANY, "a decode step of several query rows on an SJ-KVaRN cache of 256- or 512-wide heads did not run with one read of the cache", [](const test_def & c) { return c.kind == "sjw" && (c.cols > 1 || c.r > 8); });
    must(SEEN_SJ_PAIRS, "a decode step of several tokens on an SJ-KVaRN cache of paired heads did not run with one read of the cache", [](const test_def & c) {
        return c.kind == "sj" && c.type == GGML_TYPE_Q8_0 && c.cols <= 8 && c.streams == 1 && c.r*c.cols > 8;
    });
    must(SEEN_SJ_USERS, "a decode step of several users on SJ-KVaRN caches of paired heads did not run with one read for the query heads of a KV head", [](const test_def & c) {
        return c.kind == "sj" && c.type == GGML_TYPE_Q8_0 && c.streams > 1 && c.r*c.cols > 8 && c.r*c.cols <= 128 && c.cols <= 8;
    });
    must(SEEN_ATTN16, "a decode step with more than 8 query heads per KV head did not run in one launch", [](const test_def & c) { return c.kind == "attn" && c.cols == 1 && c.r > 8 && c.r <= 16 && c.r % 2 == 0; });
    must(SEEN_GATED, "norm, gate and the 8-bit rows of the output projection did not run in one launch", [](const test_def & c) { return c.kind == "gated" && c.cols <= 8; });
    must(SEEN_SJ_PROMPT, "a prompt on an SJ-KVaRN cache did not run with one launch on either side of the attention", [](const test_def & c) { return c.kind == "sj" && c.cols >= 128; });
    must(SEEN_SJ_FUSED, "the attention of a prompt on an SJ-KVaRN cache did not rotate queries and result itself", [](const test_def & c) { return c.kind == "sj" && c.cols >= 128; });
    must(SEEN_FA_REC, "no prompt attention read the records of an SJ-KVaRN cache itself", [](const test_def & c) { return c.kind == "sj" && c.streams == 1 && c.r*c.cols > 128 && c.cols > 16; });
    must(SEEN_FA_FEW, "the attention of a few tokens did not run with several heads in a tile", [](const test_def & c) { return c.kind == "attn" && c.type == GGML_TYPE_F16 && c.r > 1 && c.cols > 16 && c.cols <= 64; });
    must(SEEN_FA_FEW_SJ, "the attention of a few tokens on an SJ-KVaRN cache did not run as a prompt", [](const test_def & c) { return c.kind == "sj" && c.streams == 1 && c.r*c.cols > 128 && c.cols < 128; });
    must(SEEN_WINDOW, "no attention on the ring of a sliding window looked for the visible cells first", [](const test_def & c) { return c.arc != 0 && (c.kind == "attn" || c.kind == "kvq"); });
    must(SEEN_MLA_FRONT, "Q and the cache row of a latent KV head did not come from one launch", [](const test_def & c) { return c.kind == "mlaf" && c.mask == 0; });
    must(SEEN_MLA_FRONT_LATE, "Q and the cache row of a latent KV head did not come from one launch behind the product of the latent K", [](const test_def & c) { return c.kind == "mlaf" && c.mask == 1; });
    must(SEEN_MLA_BACK, "the product behind the attention of a latent KV head was not in one launch with its copy", [](const test_def & c) { return c.kind == "mlab" && c.r <= 32; });
    must(SEEN_MLA_BACK_LATE, "the product behind the generic attention of a latent KV head was not in one launch with its copy", [](const test_def & c) { return c.kind == "mlab" && c.r > 32; });
    must(SEEN_ATTN_MLA, "a decode step on a latent KV head did not run in one launch", [](const test_def & c) { return (c.kind == "mla" || c.kind == "mlab") && c.r <= 32 && c.cols == 1; });
    must(SEEN_ATTN_WIDE, "a decode step on an F16 cache of 256- or 512-wide heads did not run in one launch", [](const test_def & c) { return c.kind == "attn" && c.type == GGML_TYPE_F16 && c.K >= 256 && c.cols == 1; });
    must(SEEN_ATTN_WIDE_Q8, "a decode step on a Q8_0 cache of 256-wide heads did not run in one launch", [](const test_def & c) {
        return c.kind == "attn" && c.type == GGML_TYPE_Q8_0 && c.K == 256 && c.cols == 1 && (c.arc ? c.arc : c.rows) <= 2048; });
    must(SEEN_KVQ, "no attention on a quantized cache took the launch for many query rows", [](const test_def & c) { return c.kind == "kvq"; });
    must(SEEN_FA_ACT, "no attention of a prompt wrote the 8-bit rows of its output projection", prompt_act);
    must(SEEN_EXPERT_MAP, "the expert map was not built by several blocks", [](const test_def & c) { return c.kind == "moe" && c.cols >= 1024; });
    must(SEEN_PAIR, "no prompt ran the gate and up weights in one launch", [&](const test_def & c) { return !mtn_wide && c.kind == "mlp" && c.cols > 64 && c.type != GGML_TYPE_Q4_0; });
    must(SEEN_NORM_Q8, "no norm of a prompt wrote the 8-bit rows alone", [](const test_def & c) { return c.kind == "mlp" && c.bias && c.cols > 64; });
    must(SEEN_SJ_ROWS, "no prompt wrote its keys and values into an SJ-KVaRN cache in one launch", [](const test_def & c) { return c.kind == "rows" && c.hkv != 256 && c.cols >= 128; });
    must(SEEN_SJ_ROWS_FEW, "keys and values of a few tokens did not go into an SJ-KVaRN cache in one launch", [](const test_def & c) { return c.kind == "rows" && c.hkv != 256 && c.cols < 128; });
    must(SEEN_NORM_POST, "the norm behind a layer did not share a launch with the next norm", [](const test_def & c) { return c.kind == "post" && !(c.mask & 8); });
    if (g_order_q8) { // argument "order-q8"
        must(SEEN_ORDER_Q8, "Q, K and V, all with Q8_0 weights, were not moved next to each other", [](const test_def & c) {
            return c.kind == "eqkv" && c.gate == GGML_TYPE_Q8_0 && c.type == GGML_TYPE_Q8_0 && c.mask != 1;
        });
    } else {
        must(SEEN_QKV_F32, "Q, K and V with Q8_0 weights did not run in one launch", [](const test_def & c) { return c.kind == "eqkv" && c.gate == GGML_TYPE_Q8_0 && c.mask != 1; });
    }
    const char * ple_env = getenv("GGML_CUDA_AMP_PLE");
    const int    ple     = ple_env && *ple_env ? atoi(ple_env) : 15; // 15: what the child sets
    const auto   is_ple  = [&](const test_def & c, const ggml_type type, const int gate_only) { return c.kind == "ple" && c.type == type && c.mask == gate_only && (ple & (gate_only ? 1 : 2)) && (type != GGML_TYPE_F32 || (ple & 4)); };
    must(SEEN_PLE_GATE, "the gate of a per-layer embedding without a norm in front did not run in one launch", [&](const test_def & c) { return is_ple(c, GGML_TYPE_Q8_0, 1); });
    must(SEEN_PLE_NORM, "the gate of a per-layer embedding with the norm in front did not run in one launch", [&](const test_def & c) { return is_ple(c, GGML_TYPE_Q8_0, 0); });
    must(SEEN_PLE_F32, "the gate of a per-layer embedding in F32 did not run in one launch", [&](const test_def & c) { return is_ple(c, GGML_TYPE_F32, 0); });
    must(SEEN_PLE_F32_GATE, "the gate of a per-layer embedding in F32 without a norm in front did not run in one launch", [&](const test_def & c) { return is_ple(c, GGML_TYPE_F32, 1); });
    must(SEEN_SJ_ROWS_WIDE, "keys and values did not go into an SJ-KVaRN cache of 256-wide heads in one launch", [](const test_def & c) { return c.kind == "rows" && c.hkv == 256; });
    must(SEEN_SJ_ROWS_WIDE_Q, "queries of 256-wide heads did not go into the launch of their keys and values", [](const test_def & c) { return c.kind == "rows" && c.hkv == 256 && c.mask == 3 && c.cols < 128; });
    must(SEEN_HALVES, "gate and up of one matrix did not run with their GLU in one launch", [](const test_def & c) { return (c.kind == "moe" || c.kind == "glu") && c.mask > 0 && c.cols <= 8; });
    const char * on_x = getenv("GGML_CUDA_AMP_MT_GLU"), * group = getenv("GGML_CUDA_AMP_MQ8_GROUP");
    const char * norm = getenv("GGML_CUDA_AMP_NORM");
    must(SEEN_NORM_HALVES, "the norms of a layer's two halves did not join the next norm", [&](const test_def & c) { return (norm == nullptr || (atoi(norm) & 22) == 22) && c.kind == "post" && (c.mask & 14) == 2 && c.cols == 1; });
    must(SEEN_NORM_FACTOR, "the norm a router reads did not join the norm behind a layer", [&](const test_def & c) { return (norm == nullptr || (atoi(norm) & 18) == 18) && c.kind == "post" && (c.mask & 14) == 4; });
    must(SEEN_NORMS, "the norms of one row did not share a launch with the end of the layer", [&](const test_def & c) { return (norm == nullptr || (atoi(norm) & 34) == 34) && c.kind == "post" && (c.mask & 8); });
    must(SEEN_NORM_F16, "no norm of several users wrote the F16 activation of a Q8_0 product", [&](const test_def & c) { return (norm == nullptr || (atoi(norm) & 10) == 10) && c.kind == "post" && !(c.mask & 8) && c.cols >= 3; });
    must(SEEN_MQ8_GROUP, "Q, K and V of Q8_0 for several users did not run in one launch", [&](const test_def & c) { return (group == nullptr || atoi(group) != 0) && c.kind == "qkv" && c.type == GGML_TYPE_Q8_0 && c.K % 256 == 0 && c.cols >= 3 && c.cols <= 8; });
    const char * q8n = getenv("GGML_CUDA_AMP_MQ8N");
    must(SEEN_MQ8N, "no Q8_0 product of several users with rows that are no multiple of 256 values ran on the kernel for them", [&](const test_def & c) { return (q8n == nullptr || (atoi(q8n) & 1) != 0) && c.kind == "mv" && c.type == GGML_TYPE_Q8_0 && c.K % 256 != 0 && c.rows <= 8192 && c.cols >= 2 && c.cols <= 8 && !c.bias; });
    must(SEEN_MQ8N_GROUP, "Q, K and V of such rows did not run in one launch", [&](const test_def & c) { return (q8n == nullptr || (atoi(q8n) & 2) != 0) && c.kind == "qkv" && c.type == GGML_TYPE_Q8_0 && c.K % 256 != 0 && c.cols >= 2 && c.cols <= 8; });
    must(SEEN_GLU_ON_X, "gate, up and GLU of several users did not run in one launch with the result on the activation", [&](const test_def & c) { return (on_x == nullptr || (atoi(on_x) & 2) != 0) && c.kind == "glu" && c.hkv && c.mask <= 0 && c.cols >= 2 && c.cols <= 8; });
    const char * q8v = getenv("GGML_CUDA_AMP_Q8V");
    must(SEEN_Q8V, "a Q8_0 product of one token did not run with the wide loads", [&](const test_def & c) { return (q8v == nullptr || (atoi(q8v) & 1) != 0) && c.kind == "mv" && c.type == GGML_TYPE_Q8_0 && c.cols == 1 && !c.bias; });
    must(SEEN_Q8V_GLU, "gate, up and GLU of Q8_0 did not run in one launch on F32 values", [&](const test_def & c) { return (q8v == nullptr || (atoi(q8v) & 6) == 6) && c.kind == "glu" && c.type == GGML_TYPE_Q8_0 && c.cols == 1 && c.mask <= 0; });
    must(SEEN_HALVES_PROMPT, "gate and up of the experts of a prompt did not run as the halves of one matrix", [](const test_def & c) { return c.kind == "moe" && c.mask != 0 && c.cols >= 300; });
    must(SEEN_PAIR_MOE, "no prompt ran the gate and up weights of the experts in one tile", [](const test_def & c) { // amp-mx.cu: not these types
        return c.kind == "moe" && c.mask == 0 && c.cols >= 1024 && c.type != GGML_TYPE_MXFP4 && c.type != GGML_TYPE_Q4_1 && c.type != GGML_TYPE_Q5_0 && c.type != GGML_TYPE_Q5_1; });
    if (s1 & SEEN_ALONE) {
        printf("FAIL: products of one activation ran in a launch of their own, without the norms, the rotation and "
               "the cache writes behind them\n");
        ++bad;
    }
    if ((s1 & SEEN_ALONE_Q8) && (group == nullptr || atoi(group) != 0)) {
        printf("FAIL: Q8_0 products of 3 to 8 rows did not go to the launch of amp-mq8g.cu\n");
        ++bad;
    }
    if (e1 == 0) { // every check above asks for a path that engaged at least once, so on an Ampere card none at all is a failure of its own
        const char * defaults = getenv("LLAMA_DEFAULTS");
        const ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        const std::string card = dev ? ggml_backend_dev_description(dev) : "";
        bool ampere = false;
        for (const char * name : { "RTX 30", "RTX A", "A10", "A16", "A30", "A40" }) {
            ampere = ampere || card.find(name) != std::string::npos;
        }
        const bool wanted = ampere && !(defaults && std::string(defaults) == "legacy");
        printf("%s: the path did not engage (%s%s)\n", wanted ? "FAIL" : "note", card.c_str(), defaults ? ", LLAMA_DEFAULTS is set" : "");
        bad += wanted;
    }
    printf("%d of %d outputs ok\n", n - bad, n);
    return bad ? 1 : 0;
}
#endif
