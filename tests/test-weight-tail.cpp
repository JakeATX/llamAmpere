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
// Before that, the copies themselves: a buffer full of 0xFF, a weight brought into it by every function of the
// backend interface, also split over the cards (one card stands in for two), and then the padding has to read zero, with the weight in place and the
// tensor behind it untouched. Not covered: the copies of the expert cache (moe-cache.cu) and the pipeline of two cards, which leaves weights alone.
//
// test-weight-tail [levers] [copies] [type]: "levers" turns on the expert kernels that are off by default, and each of them has to have run;
// "copies" checks the copies only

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

static void set_lever(const char * name, const char * value) { // keeps what is set already
    if (getenv(name) == nullptr) {
#ifdef _WIN32
        _putenv_s(name, value);
#else
        setenv(name, value, 0);
#endif
    }
}

enum net_kind { MUL, MUL_ID, NET, NET_BIASED };

struct shape {
    net_kind     kind;
    int64_t      n_embd; // row length of the weight, of gate and up in a net
    int64_t      n_ff;
    const char * name;
};

// the tensor's padding in its buffer, as a tensor of bytes; ne[0] = 0: none
static ggml_tensor padding_of(const ggml_tensor * w) {
    const size_t size = ggml_backend_buffer_get_alloc_size(w->buffer, w) - ggml_nbytes(w);
    ggml_tensor t = *w;
    t.type  = GGML_TYPE_I8;
    t.ne[0] = (int64_t) size;
    t.ne[1] = t.ne[2] = t.ne[3] = 1;
    t.nb[0] = 1;
    t.nb[1] = t.nb[2] = t.nb[3] = size;
    t.data  = (char *) w->data + ggml_nbytes(w);
    return t;
}

static void fill_padding(ggml_backend_t backend, const ggml_tensor * w, const uint8_t value) {
    ggml_tensor t = padding_of(w);
    const size_t size = (size_t) t.ne[0];
    if (size == 0) {
        return;
    }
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

enum copy_way { SET, SET_PARTS, SET_ASYNC, SET_ASYNC_PARTS, SET_2D, SET_2D_ASYNC, SET_N, COPY, COPY_N, COPY_ASYNC, N_WAYS };

static const char * const way_names[N_WAYS] = {
    "tensor_set", "tensor_set in two parts", "tensor_set_async", "tensor_set_async in two parts", "tensor_set_2d", "tensor_set_2d_async", "tensor_set_n",
    "tensor_copy", "tensor_copy_n", "tensor_copy_async",
};

struct copy_count {
    int n     = 0;
    int n_bad = 0;
    int n_pad = 0; // of n: with padding behind the weight
};

// what a copy left: the weight, its padding, and the 64 bytes of the tensor behind it, which held 0xFF
static void check_copy(copy_count & count, const ggml_tensor * w, const std::vector<uint8_t> * bytes, const ggml_tensor * behind, const char * what, const char * where) {
    std::string wrong;
    if (bytes) {
        std::vector<uint8_t> got(ggml_nbytes(w));
        ggml_backend_tensor_get(w, got.data(), 0, got.size());
        wrong = got == *bytes ? "" : " the weight is not in place;";
    }
    const ggml_tensor pad = padding_of(w);
    if (pad.ne[0] > 0) {
        std::vector<uint8_t> got(pad.ne[0]);
        ggml_backend_tensor_get(&pad, got.data(), 0, got.size());
        const size_t left = got.size() - std::count(got.begin(), got.end(), 0);
        if (left > 0) {
            wrong += " " + std::to_string(left) + " of " + std::to_string(got.size()) + " bytes of the padding are not cleared;";
        }
        ++count.n_pad;
    }
    if (behind) {
        std::vector<uint8_t> got(ggml_nbytes(behind));
        ggml_backend_tensor_get(behind, got.data(), 0, got.size());
        wrong += std::count(got.begin(), got.end(), 0xFF) == (ptrdiff_t) got.size() ? "" : " the tensor behind was written to;";
    }
    ++count.n;
    if (!wrong.empty()) {
        ++count.n_bad;
        printf("FAIL %s, %s x %lld x %lld x %lld, %s:%s\n", what, ggml_type_name(w->type), (long long) w->ne[0], (long long) w->ne[1], (long long) w->ne[2], where, wrong.c_str());
    }
}

struct weight_shape {
    ggml_type type;
    int64_t   ne[3];
};

static const weight_shape copy_shapes[] = {
    { GGML_TYPE_Q8_0,  { 2880, 64, 4 } }, { GGML_TYPE_MXFP4, { 2880, 64, 4 } }, { GGML_TYPE_Q4_0,   { 704, 64, 4 } }, { GGML_TYPE_Q5_1, { 1056, 64, 4 } },
    { GGML_TYPE_Q4_K,  {  768, 64, 4 } }, { GGML_TYPE_IQ4_XS, { 2816, 64, 1 } }, { GGML_TYPE_Q8_0, { 1024, 64, 4 } }, // the last one has no padding
};

static std::vector<uint8_t> weight_bytes(const ggml_tensor * w) {
    const std::vector<uint8_t> & rows = quantized_rows(w->type, w->ne[0]);
    std::vector<uint8_t> bytes(ggml_nbytes(w));
    for (size_t at = 0; at < bytes.size(); at += rows.size()) {
        memcpy(bytes.data() + at, rows.data(), std::min(rows.size(), bytes.size() - at));
    }
    return bytes;
}

// from: the card a copy between buffers starts on
static void check_copies(copy_count & count, ggml_backend_t backend, ggml_backend_t from) {
    const std::string where = std::string(ggml_backend_name(from)) + " to " + ggml_backend_name(backend);
    for (const weight_shape & s : copy_shapes) {
        for (int way = 0; way < N_WAYS; ++way) {
            const ggml_init_params params = { 4*ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(params), * ctx_src = ggml_init(params);
            ggml_tensor * w      = ggml_new_tensor_3d(ctx, s.type, s.ne[0], s.ne[1], s.ne[2]);
            ggml_tensor * behind = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 64);
            ggml_tensor * src    = ggml_new_tensor_3d(ctx_src, s.type, s.ne[0], s.ne[1], s.ne[2]);
            ggml_backend_buffer_t buf     = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ggml_backend_buffer_t buf_src = ggml_backend_alloc_ctx_tensors(ctx_src, from);
            if (buf && buf_src) {
                ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                ggml_backend_buffer_set_usage(buf_src, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_buffer_clear(buf, 0xFF);
                const std::vector<uint8_t> bytes = weight_bytes(w);
                const size_t size = bytes.size(), row = w->nb[1], part = row*(size_t) (s.ne[1]*s.ne[2]/2), offset = 0;
                ggml_backend_tensor_set(src, bytes.data(), 0, size);
                switch (way) {
                    case SET:             ggml_backend_tensor_set(w, bytes.data(), 0, size); break;
                    case SET_PARTS:       ggml_backend_tensor_set(w, bytes.data(), 0, part); ggml_backend_tensor_set(w, bytes.data() + part, part, size - part); break;
                    case SET_ASYNC:       ggml_backend_tensor_set_async(backend, w, bytes.data(), 0, size); break;
                    case SET_ASYNC_PARTS: ggml_backend_tensor_set_async(backend, w, bytes.data(), 0, part); ggml_backend_tensor_set_async(backend, w, bytes.data() + part, part, size - part); break;
                    case SET_2D:          ggml_backend_tensor_set_2d(w, bytes.data(), 0, row, size/row, row, row); break;
                    case SET_2D_ASYNC:    ggml_backend_tensor_set_2d_async(backend, w, bytes.data(), 0, row, size/row, row, row); break;
                    case SET_N:           ggml_backend_tensor_set_n(&w, bytes.data(), &offset, &size, &offset, 1); break;
                    case COPY:            ggml_backend_tensor_copy(src, w); break;
                    case COPY_N:          ggml_backend_tensor_copy_n(&src, &w, 1); break;
                    case COPY_ASYNC:      ggml_backend_tensor_copy_async(from, backend, src, w); break;
                }
                ggml_backend_synchronize(from);
                ggml_backend_synchronize(backend);
                check_copy(count, w, &bytes, behind, way_names[way], where.c_str());
            } else {
                ++count.n_bad;
                printf("FAIL no memory for a weight\n");
            }
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(buf_src);
            ggml_free(ctx);
            ggml_free(ctx_src);
        }
    }
}

struct split_over {
    ggml_backend_meta_split_axis axis;
    int                          n;
};

static ggml_backend_meta_split_state split_of(const ggml_tensor * t, void * userdata) {
    const split_over & over = *(const split_over *) userdata;
    ggml_backend_meta_split_state res{};
    res.axis       = over.axis;
    res.n_segments = 1;
    res.nr[0]      = 1;
    if (over.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        for (int i = 0; i < over.n; ++i) {
            res.ne[i] = t->ne[over.axis]/over.n;
        }
    }
    return res;
}

// tensor split: every card has padding of its own behind the part it holds. The copy of a host weight in a compute buffer lies whole on every card;
// a weight that is split lies in a weight buffer, which clears the padding when the tensor is placed
static void check_split(copy_count & count, std::vector<ggml_backend_dev_t> devs, const char * where) {
    static split_over over; // read again for every tensor
    over = { GGML_BACKEND_SPLIT_AXIS_MIRRORED, (int) devs.size() };
    ggml_backend_dev_t meta = ggml_backend_meta_device(devs.data(), devs.size(), split_of, &over);
    ggml_backend_t backend  = ggml_backend_dev_init(meta, nullptr);
    if (!backend) {
        ++count.n_bad;
        printf("FAIL no backend for a split over %s\n", where);
        return;
    }
    for (const weight_shape & s : copy_shapes) {
        for (const ggml_backend_meta_split_axis axis : { GGML_BACKEND_SPLIT_AXIS_0, GGML_BACKEND_SPLIT_AXIS_1, GGML_BACKEND_SPLIT_AXIS_2, GGML_BACKEND_SPLIT_AXIS_MIRRORED }) {
            if (axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED && (s.ne[axis] % (int64_t) devs.size() != 0 ||
                    (axis == GGML_BACKEND_SPLIT_AXIS_0 && s.ne[0]/(int64_t) devs.size() % ggml_blck_size(s.type) != 0))) {
                continue;
            }
            over.axis = axis;
            const bool whole = axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
            for (const bool async : { false, true }) {
                const ggml_init_params params = { 2*ggml_tensor_overhead(), nullptr, true };
                ggml_context * ctx = ggml_init(params);
                ggml_tensor * w    = ggml_new_tensor_3d(ctx, s.type, s.ne[0], s.ne[1], s.ne[2]);
                ggml_set_name(w, "weight");
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                if (buf && !whole) { // once more on memory that was written to
                    ggml_backend_buffer_clear(buf, 0xFF);
                    ggml_backend_buffer_free(buf);
                    w->buffer = nullptr;
                    w->data   = nullptr;
                    buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                }
                if (buf) {
                    ggml_backend_buffer_set_usage(buf, whole ? GGML_BACKEND_BUFFER_USAGE_COMPUTE : GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    if (whole) {
                        ggml_backend_buffer_clear(buf, 0xFF);
                    }
                    const std::vector<uint8_t> bytes = weight_bytes(w);
                    if (async) {
                        ggml_backend_tensor_set_async(backend, w, bytes.data(), 0, bytes.size());
                    } else {
                        ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
                    }
                    ggml_backend_synchronize(backend);
                    std::vector<uint8_t> got(bytes.size());
                    ggml_backend_tensor_get(w, got.data(), 0, got.size());
                    const std::string what = std::string("a weight split along ") + (whole ? "nothing (whole on each)" :
                            "axis " + std::to_string((int) axis)) + (async ? ", async" : "");
                    if (got != bytes) {
                        ++count.n_bad;
                        printf("FAIL %s, %s: the weight is not in place\n", what.c_str(), ggml_type_name(s.type));
                    }
                    for (size_t i = 0; i < devs.size(); ++i) {
                        const ggml_tensor * mine = ggml_backend_meta_buffer_get_simple_tensor(w, i, false);
                        if (mine) {
                            check_copy(count, mine, nullptr, nullptr, what.c_str(), (std::string(where) + ", part " + std::to_string(i)).c_str());
                        } else {
                            ++count.n_bad;
                            printf("FAIL %s: no part %d\n", what.c_str(), (int) i);
                        }
                    }
                } else {
                    ++count.n_bad;
                    printf("FAIL no memory for a split weight\n");
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    }
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, BUFSIZ); // an abort keeps the lines before it
    std::string only;
    bool levers = false, only_copies = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "levers") == 0) {
            levers = true;
            set_lever("GGML_CUDA_AMP_N32", "7");
            set_lever("GGML_CUDA_AMP_MX_IQ", "1");
            set_lever("GGML_CUDA_AMP_ME_IQ", "1");
        } else if (strcmp(argv[i], "copies") == 0) {
            only_copies = true;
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
    typedef int64_t (*launches_t)(ggml_backend_t, ggml_type);
    ggml_backend_reg_t reg      = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    const bool         cuda     = strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
    const launches_t   launches = (launches_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_amp_mx_launches");

    copy_count count;
    {
        std::vector<ggml_backend_dev_t> devs;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                devs.push_back(ggml_backend_dev_get(i));
            }
        }
        for (ggml_backend_dev_t to : devs) {
            for (ggml_backend_dev_t from : devs) {
                ggml_backend_t a = ggml_backend_dev_init(to, nullptr), b = ggml_backend_dev_init(from, nullptr);
                if (a && b) {
                    check_copies(count, a, b);
                }
                ggml_backend_free(a);
                ggml_backend_free(b);
            }
        }
        check_split(count, { devs[0], devs[0] }, "one card as two");
        if (devs.size() > 1) {
            check_split(count, { devs[0], devs[1] }, "two cards");
        }
        printf("copies on %d card(s): %d checked, %d with padding, %d failed\n", (int) devs.size(), count.n, count.n_pad, count.n_bad);
        if (count.n_pad == 0 && !cuda) {
            printf("copies: SKIPPED, a backend without padding\n");
        } else if (count.n_pad == 0) {
            printf("FAIL no copy had padding behind it, nothing was tested\n");
            ++count.n_bad;
        }
    }
    if (only_copies) {
        ggml_backend_free(backend);
        return count.n_bad == 0 ? 0 : 1;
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
    if (levers) { // the graphs prove nothing about a kernel that did not run
        for (const ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_MXFP4 }) {
            if (!only.empty() && only != ggml_type_name(type)) {
                continue;
            }
            const int64_t n = launches ? launches(backend, type) : cuda ? 0 : -1;
            if (n < 0) {
                printf("prompt kernel of experts: SKIPPED, it does not run on this card\n");
                break;
            }
            printf("prompt kernel of experts, %s: %lld launches on rows with a tail\n", ggml_type_name(type), (long long) n);
            if (n == 0) {
                printf("FAIL the kernel did not run on such rows of %s\n", ggml_type_name(type));
                ++n_bad;
            }
        }
    }
    printf("%d graphs, %d failed\n", n_run, n_bad);
    ggml_backend_free(backend);
    return n_bad == 0 && count.n_bad == 0 && n_run > 0 ? 0 : 1;
}
