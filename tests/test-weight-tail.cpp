// The bytes behind the last row of a weight must not reach a result.
//
// Kernels read a row in steps, and the last step of the last row ends behind the tensor. The padding there is cleared when a weight buffer is made, but
// not in a compute buffer: that is where the scheduler puts its copy of a weight that lives in host memory (experts in RAM). Leftovers read as a scale
// can be inf or NaN, and 0*NaN is NaN.
//
// Every graph runs twice on the card with the same numbers, first with zeros behind the weights and then with 0xFF (a NaN as F16, the largest exponent
// as a byte), and has to give the same bits. All formats the CPU quantizer makes, row lengths that end within a step, and token counts on both sides
// of the switches between kernels: single mat-muls, mat-muls by experts, and whole expert nets with and without biases. The last expert is always used.
//
// test-weight-tail [levers] [type]: "levers" turns on the expert kernels that are off by default

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

static constexpr int N_EXPERT = 8;
static constexpr int N_USED   = 4;

static bool is_finite(const float v) { // also with -ffast-math
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return (u & 0x7f800000u) != 0x7f800000u;
}

// rows of random values in a format, 64 different ones; empty: the CPU cannot make it
static const std::vector<uint8_t> & quantized_rows(const ggml_type type, const int64_t n) {
    static std::map<std::pair<int, int64_t>, std::vector<uint8_t>> cache;
    std::vector<uint8_t> & rows = cache[{ (int) type, n }];
    if (rows.empty()) {
        std::mt19937 rng(31*(unsigned) n + (unsigned) type);
        std::normal_distribution<float> dist(0.0f, 0.03f);
        std::vector<float> values(64*n), imatrix(n, 1.0f);
        for (float & v : values) {
            v = dist(rng);
        }
        rows.resize(64*ggml_row_size(type, n));
        ggml_quantize_chunk(type, values.data(), rows.data(), 0, 64, n, imatrix.data());
    }
    return rows;
}

struct graph_builder {
    ggml_backend_t backend;
    ggml_context * ctx_w;
    ggml_context * ctx;
    std::mt19937   rng{ 42 };
    std::vector<ggml_tensor *> weights;
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> data;

    explicit graph_builder(ggml_backend_t backend) : backend(backend) {
        const ggml_init_params params = { 128*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx_w = ggml_init(params);
        ctx   = ggml_init(params);
    }
    ~graph_builder() {
        ggml_free(ctx_w);
        ggml_free(ctx);
    }
    ggml_tensor * weight(const ggml_type type, const int64_t n, const int64_t m, const int64_t experts) {
        ggml_tensor * w = ggml_new_tensor_3d(ctx_w, type, n, m, experts);
        const std::vector<uint8_t> & rows = quantized_rows(type, n);
        std::vector<uint8_t> bytes(ggml_nbytes(w));
        const size_t row = ggml_row_size(type, n);
        for (int64_t i = 0; i < m*experts; ++i) {
            memcpy(bytes.data() + i*row, rows.data() + (size_t) ((7*i + i/64) % 64)*row, row);
        }
        weights.push_back(w);
        data.push_back({ w, std::move(bytes) });
        return w;
    }
    ggml_tensor * floats(ggml_tensor * t, const float scale) {
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            const float v = scale*dist(rng);
            memcpy(bytes.data() + i*sizeof(float), &v, sizeof(v));
        }
        data.push_back({ t, std::move(bytes) });
        return t;
    }
    ggml_tensor * selected(const int n_tokens) { // the last expert for every token, and three others
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, n_tokens);
        std::vector<uint8_t> bytes(ggml_nbytes(ids));
        for (int t = 0; t < n_tokens; ++t) {
            for (int i = 0; i < N_USED; ++i) {
                const int32_t id = i == 0 ? N_EXPERT - 1 : (t + i) % (N_EXPERT - 1);
                memcpy(bytes.data() + (t*N_USED + i)*sizeof(id), &id, sizeof(id));
            }
        }
        data.push_back({ ids, std::move(bytes) });
        return ids;
    }
};

enum net_kind { MUL, MUL_ID, NET, NET_BIASED };

struct shape {
    net_kind     kind;
    int64_t      n_embd; // row length of the weight, of gate and up in a net
    int64_t      n_ff;
    const char * name;
};

// the tensor's padding in its buffer
static void fill_padding(ggml_backend_t backend, const ggml_tensor * w, const uint8_t value) {
    const size_t size = ggml_backend_buffer_get_alloc_size(w->buffer, w) - ggml_nbytes(w);
    if (size == 0) {
        return;
    }
    ggml_tensor t = *w;
    t.type  = GGML_TYPE_I8;
    t.ne[0] = (int64_t) size;
    t.ne[1] = t.ne[2] = t.ne[3] = 1;
    t.nb[0] = 1;
    t.nb[1] = t.nb[2] = t.nb[3] = size;
    t.data  = (char *) w->data + ggml_nbytes(w);
    const std::vector<uint8_t> bytes(size, value);
    ggml_backend_tensor_set_async(backend, &t, bytes.data(), 0, size);
    ggml_backend_synchronize(backend);
}

static ggml_tensor * build(graph_builder & b, const shape & s, const ggml_type type, const ggml_type type_down, const int n_tokens) {
    ggml_context * ctx = b.ctx;
    if (s.kind == MUL) {
        ggml_tensor * x = b.floats(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.n_embd, n_tokens), 1.0f);
        return ggml_mul_mat(ctx, b.weight(type, s.n_embd, s.n_ff, 1), x);
    }
    ggml_tensor * x   = b.floats(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.n_embd, 1, n_tokens), 1.0f);
    ggml_tensor * ids = b.selected(n_tokens);
    if (s.kind == MUL_ID) {
        return ggml_mul_mat_id(ctx, b.weight(type, s.n_embd, s.n_ff, N_EXPERT), x, ids);
    }
    const bool biased = s.kind == NET_BIASED;
    const auto product = [&](const ggml_type t, const int64_t n, const int64_t m, ggml_tensor * in) {
        ggml_tensor * out = ggml_mul_mat_id(ctx, b.weight(t, n, m, N_EXPERT), in, ids);
        return biased ? ggml_add_id(ctx, out, b.floats(ggml_new_tensor_2d(b.ctx_w, GGML_TYPE_F32, m, N_EXPERT), 0.1f), ids) : out;
    };
    ggml_tensor * up   = product(type, s.n_embd, s.n_ff, x);
    ggml_tensor * gate = product(type, s.n_embd, s.n_ff, x);
    ggml_tensor * act  = biased ? ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f) : ggml_mul(ctx, up, ggml_silu(ctx, gate));
    ggml_tensor * down = product(type_down, s.n_ff, s.n_embd, act);
    ggml_tensor * out  = ggml_mul(ctx, down, b.floats(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, N_USED, n_tokens), 0.25f));
    ggml_tensor * sum  = ggml_view_2d(ctx, out, s.n_embd, n_tokens, out->nb[2], 0);
    for (int i = 1; i < N_USED; ++i) {
        sum = ggml_add(ctx, sum, ggml_view_2d(ctx, out, s.n_embd, n_tokens, out->nb[2], i*out->nb[1]));
    }
    return sum;
}

enum verdict { SAME, OTHER_BITS, NOT_FINITE, NOT_RUN, BROKEN };

static verdict run(ggml_backend_t backend, const shape & s, const ggml_type type, const ggml_type type_down, const int n_tokens) {
    graph_builder b(backend);
    ggml_tensor * out = build(b, s, type, type_down, n_tokens);
    ggml_cgraph * gf  = ggml_new_graph(b.ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) {
            return NOT_RUN;
        }
    }
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(b.ctx_w, backend);
    ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors(b.ctx, backend);
    verdict res = buf_w && buf ? SAME : NOT_RUN;
    std::vector<float> clean, dirty;
    if (res == SAME) {
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_COMPUTE); // as the scheduler's copies
        for (std::vector<float> * result : { &clean, &dirty }) {
            for (const auto & [t, bytes] : b.data) {
                ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
            }
            for (const ggml_tensor * w : b.weights) {
                fill_padding(backend, w, result == &clean ? 0x00 : 0xFF);
            }
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                res = BROKEN;
                break;
            }
            result->resize(ggml_nelements(out));
            ggml_backend_tensor_get(out, result->data(), 0, ggml_nbytes(out));
        }
    }
    for (size_t i = 0; res == SAME && i < clean.size(); ++i) {
        if (!is_finite(clean[i])) {
            res = BROKEN;
        } else if (memcmp(&clean[i], &dirty[i], sizeof(float)) != 0) {
            res = OTHER_BITS;
            for (const float v : dirty) {
                res = is_finite(v) ? res : NOT_FINITE;
            }
        }
    }
    ggml_backend_buffer_free(buf_w);
    ggml_backend_buffer_free(buf);
    return res;
}

int main(int argc, char ** argv) {
    std::string only;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "levers") == 0) {
#ifndef _WIN32
            setenv("GGML_CUDA_AMP_N32", "7", 0);
            setenv("GGML_CUDA_AMP_MX_IQ", "1", 0);
            setenv("GGML_CUDA_AMP_ME_IQ", "1", 0);
#endif
        } else {
            only = argv[i];
        }
    }
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend) {
        printf("no GPU, skipped\n");
        return 0;
    }

    const ggml_type types[] = {
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4, GGML_TYPE_IQ4_NL,
        GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S,
    };
    const shape shapes[] = {
        { MUL,        2880,  512, "one matrix"                    },
        { MUL,        2304,  512, "one matrix"                    },
        { MUL,         704, 1024, "one matrix"                    },
        { MUL_ID,     2880, 1024, "gate or up of 2880 values"     },
        { MUL_ID,     2816,  704, "gate or up of 2816 values"     },
        { MUL_ID,      768, 2048, "down of 768 values"            },
        { MUL_ID,      704, 2816, "down of 704 values"            },
        { MUL_ID,     1056,  992, "a row of 33 blocks"            },
        { NET,        2816,  704, "expert net"                    },
        { NET,        2304,  768, "expert net"                    },
        { NET,        1056,  992, "expert net, rows of 33 blocks" },
        { NET_BIASED, 2880, 2880, "expert net with biases"        },
        { NET_BIASED, 1056,  992, "expert net with biases"        },
    };
    int n_run = 0, n_bad = 0;
    for (const ggml_type type : types) {
        if (!only.empty() && only != ggml_type_name(type)) {
            continue;
        }
        for (const shape & s : shapes) {
            const int64_t block = ggml_blck_size(type);
            ggml_type type_down = type;
            if (s.n_embd % block != 0) {
                continue;
            }
            if (s.kind >= NET && s.n_ff % block != 0) { // as in the files: the down matrix in a format of 32 values
                type_down = GGML_TYPE_Q5_1;
                if (s.n_ff % ggml_blck_size(type_down) != 0) {
                    continue;
                }
            }
            for (const int n_tokens : { 1, 2, 4, 16, 33, 128, 512, 1024 }) {
                const verdict v = run(backend, s, type, type_down, n_tokens);
                if (v == NOT_RUN) {
                    continue;
                }
                ++n_run;
                if (v != SAME) {
                    ++n_bad;
                    printf("FAIL %s, %s, %lld x %lld, %d tokens: %s\n", ggml_type_name(type), s.name, (long long) s.n_embd, (long long) s.n_ff, n_tokens,
                            v == NOT_FINITE ? "the bytes behind the weights make the result NaN" : v == OTHER_BITS ? "the bytes behind the weights change the result" :
                            "no sound result with zeros behind the weights either");
                }
            }
        }
    }
    printf("%d graphs, %d failed\n", n_run, n_bad);
    ggml_backend_free(backend);
    return n_bad == 0 && n_run > 0 ? 0 : 1;
}
