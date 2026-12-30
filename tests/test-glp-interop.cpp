// GLP v1-v4 control vector files (common/glp.h), their graph (llama_adapter_cvec) and the --decensor preset paths.
// Needs no model files: the vector files and a small llama model are generated.

#include "arg.h"
#include "common.h"
#include "decensor.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "glp.h"
#include "llama-adapter.h"
#include "llama.h"
#include "preset.h"
#include "test-kv-writer.h"
#include "test-portable-env.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

static int g_failures = 0;
static int g_checks   = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, std::string(msg).c_str()); \
        g_failures++; \
    } \
} while (0)

static const char * const HOOK_RESIDUAL = "residual_stream_post_layer";

static std::string tmp_path(const std::string & name) {
    return (std::filesystem::temp_directory_path() / ("test_glp_interop_" + name)).string();
}

//
// vector file fixtures
//

struct vec_file {
    std::map<std::string, uint32_t>    u32;
    std::map<std::string, int32_t>     i32;
    std::map<std::string, float>       f32;
    std::map<std::string, bool>        flag;
    std::map<std::string, std::string> str;

    std::map<std::string, std::vector<float>> tensors;

    std::string tensor_f16; // this tensor is written as F16
    std::string tensor_2d;  // this tensor is written as [n/2, 2]

    std::string write(const std::string & name) const {
        const std::string path = tmp_path(name);

        size_t mem = 4096;
        for (const auto & it : tensors) {
            mem += ggml_tensor_overhead() + it.second.size() * sizeof(float) + 64;
        }
        ggml_init_params params = { mem, nullptr, false };
        ggml_context * ctx  = ggml_init(params);
        gguf_context * gguf = gguf_init_empty();

        for (const auto & it : u32)  { gguf_set_val_u32 (gguf, it.first.c_str(), it.second); }
        for (const auto & it : i32)  { gguf_set_val_i32 (gguf, it.first.c_str(), it.second); }
        for (const auto & it : f32)  { gguf_set_val_f32 (gguf, it.first.c_str(), it.second); }
        for (const auto & it : flag) { gguf_set_val_bool(gguf, it.first.c_str(), it.second); }
        for (const auto & it : str)  { gguf_set_val_str (gguf, it.first.c_str(), it.second.c_str()); }

        for (const auto & it : tensors) {
            const int64_t n = (int64_t) it.second.size();
            ggml_tensor * t = nullptr;
            if (it.first == tensor_f16) {
                t = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n);
                ggml_fp32_to_fp16_row(it.second.data(), (ggml_fp16_t *) t->data, n);
            } else {
                t = it.first == tensor_2d ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n / 2, 2) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
                std::memcpy(t->data, it.second.data(), it.second.size() * sizeof(float));
            }
            ggml_set_name(t, it.first.c_str());
            gguf_add_tensor(gguf, t);
        }

        CHECK(gguf_write_to_file(gguf, path.c_str(), false), "write " + path);
        gguf_free(gguf);
        ggml_free(ctx);
        return path;
    }
};

static std::string row_name(const char * prefix, int layer, int dir) {
    return std::string(prefix) + "." + std::to_string(layer) + (dir > 0 ? "." + std::to_string(dir) : "");
}

static double dot(const float * a, const float * b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += (double) a[i] * (double) b[i];
    }
    return sum;
}

// removes the components along the unit rows of basis, then optionally normalizes
static std::vector<float> random_orthogonal(std::mt19937 & rng, const std::vector<std::vector<float>> & basis, int width, bool normalize) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> x(width);
    for (double & v : x) {
        v = nd(rng);
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto & b : basis) {
            double d = 0.0;
            for (int i = 0; i < width; ++i) {
                d += x[i] * (double) b[i];
            }
            for (int i = 0; i < width; ++i) {
                x[i] -= d * (double) b[i];
            }
        }
    }
    double norm = 1.0;
    if (normalize) {
        norm = 0.0;
        for (double v : x) {
            norm += v * v;
        }
        norm = std::sqrt(norm);
    }
    std::vector<float> out(width);
    for (int i = 0; i < width; ++i) {
        out[i] = (float) (x[i] / norm);
    }
    return out;
}

static const int N_LAYER = 8;
static const int N_EMBD  = 64;

static vec_file make_file(uint32_t version, const std::string & mode, const std::vector<int> & layers, int rank, int width, uint32_t seed = 1) {
    std::mt19937 rng(seed);
    vec_file f;
    f.u32["glp.spec_version"] = version;
    f.str["glp.mode"]         = mode;
    f.str["glp.hook_point"]   = HOOK_RESIDUAL;
    if (rank > 1) {
        f.u32["glp.rank"]         = (uint32_t) rank;
        f.flag["glp.orthonormal"] = true;
    }
    for (int layer : layers) {
        std::vector<std::vector<float>> basis;
        for (int j = 0; j < rank; ++j) {
            basis.push_back(random_orthogonal(rng, basis, width, true));
            f.tensors[row_name("direction", layer, j)] = basis.back();
        }
    }
    return f;
}

// w_j = v_j + u_j with u_j orthogonal to all directions of the layer, so that W V^T = I
static void add_probes(vec_file & f, const std::vector<int> & layers, int rank, int width, uint32_t seed = 2, float gain = 0.1f) {
    std::mt19937 rng(seed);
    for (int layer : layers) {
        std::vector<std::vector<float>> basis;
        for (int j = 0; j < rank; ++j) {
            basis.push_back(f.tensors.at(row_name("direction", layer, j)));
        }
        for (int j = 0; j < rank; ++j) {
            std::vector<float> w = random_orthogonal(rng, basis, width, false);
            for (int i = 0; i < width; ++i) {
                w[i] = basis[j][i] + gain * w[i];
            }
            f.tensors[row_name("probe", layer, j)] = w;
        }
    }
}

static std::string hash_rows(const vec_file & f, const std::vector<const char *> & prefixes, const std::vector<int> & layers, int rank) {
    std::vector<float> all;
    for (const char * prefix : prefixes) {
        for (int layer : layers) {
            for (int j = 0; j < rank; ++j) {
                const auto & t = f.tensors.at(row_name(prefix, layer, j));
                all.insert(all.end(), t.begin(), t.end());
            }
        }
    }
    return common_glp_sha256(all.data(), all.size() * sizeof(float));
}

static common_glp_load_params load_params(int n_streams = 1) {
    common_glp_load_params p;
    p.n_layer   = N_LAYER;
    p.n_embd    = N_EMBD;
    p.n_streams = n_streams;
    return p;
}

static common_glp_data load_ok(const vec_file & f, const std::string & what, const common_glp_load_params & p = load_params()) {
    const std::string path = f.write("ok.gguf");
    common_glp_data data;
    std::string err;
    CHECK(common_glp_is_glp_file(path), what + ": detected as GLP");
    CHECK(common_glp_load(path, p, data, err), what + ": " + err);
    std::remove(path.c_str());
    return data;
}

// the message has to name the broken rule, so that a file is not refused for an unrelated reason
static void check_refused(const vec_file & f, const std::string & expected, const std::string & what, const common_glp_load_params & p = load_params()) {
    const std::string path = f.write("refused.gguf");
    common_glp_data data;
    std::string err;
    const bool ok = common_glp_load(path, p, data, err);
    CHECK(!ok, what + ": must be refused");
    CHECK(ok || err.find(expected) != std::string::npos, what + ": unexpected message: " + err);
    std::remove(path.c_str());
}

static bool has_warning(const common_glp_data & data, const std::string & text) {
    return std::any_of(data.warnings.begin(), data.warnings.end(), [&](const std::string & w) { return w.find(text) != std::string::npos; });
}

//
// graph
//

struct layer_edit {
    int width = 0;
    int rank  = 0;
    bool relu = false;
    enum llama_cvec_stream_convention conv = LLAMA_CVEC_STREAM_SINGLE;

    std::vector<std::vector<float>> read;
    std::vector<std::vector<float>> write;
    std::vector<double> alpha;
    std::vector<double> bias;
};

// expected parameters straight from the fixture, not from the loader
static layer_edit make_edit(const vec_file & f, int layer, int rank, int width) {
    layer_edit e;
    e.width = width;
    e.rank  = rank;
    e.alpha.assign(rank, 1.0);
    e.bias.assign(rank, 0.0);
    for (int j = 0; j < rank; ++j) {
        const auto & v = f.tensors.at(row_name("direction", layer, j));
        const auto   w = f.tensors.find(row_name("probe", layer, j));
        e.write.push_back(v);
        e.read.push_back(w == f.tensors.end() ? v : w->second);
    }
    return e;
}

static std::vector<double> delta_f64(const layer_edit & e, const std::vector<double> & x) {
    std::vector<double> out(e.width, 0.0);
    for (int j = 0; j < e.rank; ++j) {
        double c = -e.bias[j];
        for (int i = 0; i < e.width; ++i) {
            c += (double) e.read[j][i] * x[i];
        }
        if (e.relu) {
            c = std::max(c, 0.0);
        }
        for (int i = 0; i < e.width; ++i) {
            out[i] += e.alpha[j] * c * (double) e.write[j][i];
        }
    }
    return out;
}

// x: [H, S, T]
static std::vector<double> reference_f64(const layer_edit & e, const std::vector<float> & x, int H, int S, int T) {
    std::vector<double> y(x.begin(), x.end());
    for (int t = 0; t < T; ++t) {
        double * row = y.data() + (size_t) t * S * H;
        const std::vector<double> in(row, row + (size_t) S * H);

        if (S > 1 && e.conv == LLAMA_CVEC_STREAM_CONCAT) {
            const std::vector<double> d = delta_f64(e, in);
            for (int i = 0; i < S * H; ++i) {
                row[i] -= d[i];
            }
        } else if (S > 1 && e.conv == LLAMA_CVEC_STREAM_MEAN) {
            std::vector<double> mean(H, 0.0);
            for (int i = 0; i < S * H; ++i) {
                mean[i % H] += in[i] / S;
            }
            const std::vector<double> d = delta_f64(e, mean);
            for (int i = 0; i < S * H; ++i) {
                row[i] -= d[i % H];
            }
        } else {
            const int n = S > 1 && e.conv == LLAMA_CVEC_STREAM_SINGLE ? 1 : S;
            for (int s = 0; s < n; ++s) {
                const std::vector<double> d = delta_f64(e, std::vector<double>(in.begin() + (size_t) s * H, in.begin() + (size_t) (s + 1) * H));
                for (int i = 0; i < H; ++i) {
                    row[(size_t) s * H + i] -= d[i];
                }
            }
        }
    }
    return y;
}

static std::vector<float> run_graph(ggml_backend_t backend, const common_glp_data & data, int layer, const std::vector<float> & x, int H, int S, int T) {
    const int64_t W = data.width;
    const int64_t k = data.n_dir;
    const size_t  stride = (size_t) W * k;

    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * t_x = S > 1 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, S, T) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
    ggml_tensor * t_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, k);
    ggml_tensor * t_v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, W);
    ggml_tensor * t_b = data.biases.empty() ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);

    ggml_tensor * t_y = llama_adapter_cvec::build_project_graph(ctx, t_x, t_w, t_v, data.mode, t_b, data.stream_convention, S);
    CHECK(ggml_are_same_shape(t_x, t_y), "the edit keeps the shape");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_y);
    CHECK(ggml_graph_n_nodes(gf) <= 24, "node count is within the budget of get_n_nodes");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr, "allocate graph");

    const float * dirs   = data.directions.data() + (size_t) layer * stride;
    const float * probes = data.probes.empty() ? dirs : data.probes.data() + (size_t) layer * stride;
    std::vector<float> v_t(stride);
    llama_adapter_cvec::scaled_transpose(dirs, data.alphas.data() + (size_t) layer * k, (int32_t) W, (int32_t) k, v_t.data());

    ggml_backend_tensor_set(t_x, x.data(),   0, ggml_nbytes(t_x));
    ggml_backend_tensor_set(t_w, probes,     0, ggml_nbytes(t_w));
    ggml_backend_tensor_set(t_v, v_t.data(), 0, ggml_nbytes(t_v));
    if (t_b) {
        ggml_backend_tensor_set(t_b, data.biases.data() + (size_t) layer * k, 0, ggml_nbytes(t_b));
    }

    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "compute graph");

    std::vector<float> y(x.size());
    ggml_backend_tensor_get(t_y, y.data(), 0, y.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return y;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<double> & b) {
    double err = a.size() == b.size() ? 0.0 : std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        const double d = std::fabs((double) a[i] - b[i]);
        if (std::isnan(d)) {
            return std::numeric_limits<double>::infinity();
        }
        err = std::max(err, d);
    }
    return err;
}

static std::vector<float> random_input(uint32_t seed, size_t n) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(n);
    for (float & v : x) {
        v = nd(rng);
    }
    return x;
}

static void check_graph(ggml_backend_t backend, const std::string & what, const common_glp_data & data, int layer, const layer_edit & e, int S) {
    for (int T : { 1, 6, 32 }) {
        const std::vector<float> x = random_input(100 + T, (size_t) N_EMBD * S * T);
        const std::vector<float> y = run_graph(backend, data, layer, x, N_EMBD, S, T);
        const double err = max_abs_diff(y, reference_f64(e, x, N_EMBD, S, T));
        CHECK(err < 1e-4, what + " (T=" + std::to_string(T) + "): max_err=" + std::to_string(err));

        // a few rows can all be below the clamp, many cannot
        const double moved = max_abs_diff(y, std::vector<double>(x.begin(), x.end()));
        CHECK(T < 32 || moved > 1e-3, what + ": the edit must change the input");
    }
}

//
// tests
//

static void test_sha256() {
    CHECK(common_glp_sha256("", 0)    == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 of nothing");
    CHECK(common_glp_sha256("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 of abc");
    const std::string two_blocks = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(common_glp_sha256(two_blocks.data(), two_blocks.size()) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "sha256 of two blocks");
}

static void test_v1(ggml_backend_t backend) {
    const std::vector<int> layers = { 0, 2, 5 };

    vec_file f = make_file(1, "project", layers, 1, N_EMBD);
    f.f32["glp.alpha_default"] = 2.5f;

    const common_glp_data data = load_ok(f, "v1 project");
    CHECK(data.mode == LLAMA_CVEC_MODE_PROJECT, "v1 mode");
    CHECK(data.layer_mask.size() == (size_t) N_LAYER && data.layer_mask[0] && !data.layer_mask[1] && data.layer_mask[2] && data.layer_mask[5], "v1 layer mapping");
    CHECK(data.il_start == 0 && data.il_end == N_LAYER - 1 && data.n_active == 3, "v1 range starts at layer 0");
    CHECK(data.alphas[0] == 2.5f, "v1 uses glp.alpha_default");
    for (int layer : layers) {
        CHECK(std::memcmp(data.directions.data() + (size_t) layer * N_EMBD, f.tensors.at(row_name("direction", layer, 0)).data(), N_EMBD * sizeof(float)) == 0,
                "v1 direction bytes are unchanged");
        layer_edit e = make_edit(f, layer, 1, N_EMBD);
        e.alpha[0] = 2.5;
        check_graph(backend, "v1 project", data, layer, e, 1);
    }

    common_glp_load_params p = load_params();
    p.alpha_explicit = true;
    p.alpha          = 0.75f;
    CHECK(load_ok(f, "v1 explicit alpha", p).alphas[0] == 0.75f, "an explicit strength replaces glp.alpha_default");
    p.alpha = 0.0f;
    CHECK(load_ok(f, "v1 alpha 0", p).n_active == 0, "alpha 0 edits no layer");
    f.f32["glp.alpha_default"] = 0.0f;
    CHECK(load_ok(f, "v1 alpha_default 0").n_active == 0, "glp.alpha_default 0 edits no layer");
    f.f32.erase("glp.alpha_default");
    CHECK(load_ok(f, "v1 no alpha_default").alphas[0] == 1.0f, "the default of glp.alpha_default is 1");

    f.str.erase("glp.hook_point");
    CHECK(load_ok(f, "v1 without hook point").hook_point == HOOK_RESIDUAL, "v1 default hook point");

    f.str["glp.derived_at"] = "ffn_out_pre_residual";
    CHECK(has_warning(load_ok(f, "transferred vector"), "ffn_out_pre_residual"), "a transferred vector is reported");
    f.str["glp.derived_at"] = HOOK_RESIDUAL;
    CHECK(load_ok(f, "derived at the hook point").warnings.empty(), "no warning for a native vector");

    f.u32.erase("glp.spec_version");
    f.i32["glp.spec_version"] = 1;
    load_ok(f, "int32 spec version");

    p = load_params();
    p.layer_start = 1;
    p.layer_end   = 3;
    const common_glp_data ranged = load_ok(f, "v1 layer range", p);
    CHECK(ranged.il_start == 1 && ranged.il_end == 3 && ranged.n_active == 1 && has_warning(ranged, "leaves out 2 of the 3"), "v1 layer range");

    vec_file add = make_file(1, "add", layers, 1, N_EMBD);
    for (auto & it : add.tensors) {
        for (float & v : it.second) {
            v *= 3.0f; // additive vectors have any norm
        }
    }
    const common_glp_data data_add = load_ok(add, "v1 add");
    CHECK(data_add.mode == LLAMA_CVEC_MODE_ADD && data_add.n_active == 3, "v1 add");
}

static void test_v2(ggml_backend_t backend) {
    const std::vector<int> layers = { 0, 3 };
    for (int rank : { 2, 3 }) {
        vec_file f = make_file(2, "project", layers, rank, N_EMBD, 10 + rank);
        f.f32["glp.alpha_default"] = 1.5f;
        f.str["glp.dir_scales"]    = rank == 2 ? "1.0,0.5" : "1.0, 0.5, 0.25";
        f.str["glp.layer_scales"]  = "3:2.0";

        const common_glp_data data = load_ok(f, "v2 rank " + std::to_string(rank));
        CHECK(data.n_dir == rank, "v2 rank");
        for (int layer : layers) {
            layer_edit e = make_edit(f, layer, rank, N_EMBD);
            for (int j = 0; j < rank; ++j) {
                e.alpha[j] = 1.5 * (j == 0 ? 1.0 : j == 1 ? 0.5 : 0.25) * (layer == 3 ? 2.0 : 1.0);
            }
            check_graph(backend, "v2 rank " + std::to_string(rank) + " layer " + std::to_string(layer), data, layer, e, 1);
        }
    }

    vec_file f = make_file(2, "project", layers, 2, N_EMBD);
    f.str["glp.layer_scales"] = "0:0";
    CHECK(load_ok(f, "layer scale 0").n_active == 1, "a layer with scale 0 is not edited");

    f.str["glp.layer_scales"] = "1:2.0";
    check_refused(f, "glp.layer_scales names layer 1", "layer scale without direction");
    f.str["glp.layer_scales"] = "0:1,0:2";
    check_refused(f, "duplicate", "duplicate layer scale");
    f.str["glp.layer_scales"] = "0:nan";
    check_refused(f, "non-finite", "NaN layer scale");
    f.str.erase("glp.layer_scales");
    f.str["glp.dir_scales"] = "1.0";
    check_refused(f, "glp.dir_scales has 1 values", "wrong number of direction scales");
    f.str["glp.dir_scales"] = "1.0,inf";
    check_refused(f, "non-finite", "infinite direction scale");
}

static void test_v4_clamp(ggml_backend_t backend) {
    const int rank = 2;
    vec_file f = make_file(4, "project", { 1 }, rank, N_EMBD, 20);
    f.str["glp.clamp"]              = "relu";
    f.str["glp.orientation_margin"] = "1:0.5,1.1:0.25";
    check_refused(f, "glp.orientation_margin entry '1:0.5'", "rank-k margin without direction");
    f.str["glp.orientation_margin"] = "1.0:0.5,1.1:0.25";

    const common_glp_data data = load_ok(f, "v4 relu");
    CHECK(data.mode == LLAMA_CVEC_MODE_PROJECT_POS && data.warnings.empty(), "v4 relu mode");

    layer_edit e = make_edit(f, 1, rank, N_EMBD);
    e.relu = true;
    check_graph(backend, "v4 relu", data, 1, e, 1);

    // rows with coefficients (+2, +1), (-2, -1) and (+2, -1)
    const double coef[3][2] = { { 2.0, 1.0 }, { -2.0, -1.0 }, { 2.0, -1.0 } };
    const std::vector<float> rest = random_input(5, N_EMBD);
    std::vector<float> x((size_t) 3 * N_EMBD);
    for (int r = 0; r < 3; ++r) {
        const double d0 = dot(rest.data(), e.write[0].data(), N_EMBD);
        const double d1 = dot(rest.data(), e.write[1].data(), N_EMBD);
        for (int i = 0; i < N_EMBD; ++i) {
            x[(size_t) r * N_EMBD + i] = (float) (rest[i] + (coef[r][0] - d0) * e.write[0][i] + (coef[r][1] - d1) * e.write[1][i]);
        }
    }
    const std::vector<float> y = run_graph(backend, data, 1, x, N_EMBD, 1, 3);
    for (int r = 0; r < 3; ++r) {
        for (int j = 0; j < 2; ++j) {
            const double left = dot(y.data() + (size_t) r * N_EMBD, e.write[j].data(), N_EMBD);
            CHECK(std::fabs(left - std::min(coef[r][j], 0.0)) < 1e-4, "relu removes only positive components");
        }
    }
    CHECK(std::memcmp(y.data() + N_EMBD, x.data() + N_EMBD, N_EMBD * sizeof(float)) == 0, "relu keeps a negative row bit-identical");

    // thresholds
    vec_file tau = f;
    tau.f32["glp.clamp_tau"] = 0.5f;
    e.bias = { 0.5, 0.5 };
    check_graph(backend, "v4 clamp_tau", load_ok(tau, "clamp_tau"), 1, e, 1);
    tau.str["glp.layer_taus"] = "1:0.25";
    e.bias = { 0.25, 0.25 };
    check_graph(backend, "v4 layer_taus per layer", load_ok(tau, "layer_taus"), 1, e, 1);
    tau.str["glp.layer_taus"] = "1.1:0.125";
    e.bias = { 0.5, 0.125 };
    check_graph(backend, "v4 layer_taus per row", load_ok(tau, "layer_taus row"), 1, e, 1);
    tau.str["glp.layer_taus"] = "1:-0.25";
    check_refused(tau, "must not be negative", "negative layer_taus");
    tau.str.erase("glp.layer_taus");
    tau.f32["glp.clamp_tau"] = -0.5f;
    check_refused(tau, "must not be negative", "negative clamp_tau");
    tau.f32["glp.clamp_tau"] = std::numeric_limits<float>::quiet_NaN();
    check_refused(tau, "glp.clamp_tau is not finite", "NaN clamp_tau");

    for (const char * margin : { "1.0:0.5,1.1:0", "1.0:0.5,1.1:-0.25" }) {
        vec_file bad = f;
        bad.str["glp.orientation_margin"] = margin;
        check_refused(bad, "must be positive", "margin that is not positive");
    }
    vec_file unattested = f;
    unattested.str.erase("glp.orientation_margin");
    CHECK(has_warning(load_ok(unattested, "relu without margin"), "glp.orientation_margin"), "relu without margins is reported");
}

static void test_v4_oblique(ggml_backend_t backend) {
    const std::vector<int> layers = { 0, 4 };

    for (int rank : { 1, 2 }) {
        for (const char * clamp : { "none", "relu" }) {
            vec_file f = make_file(4, "project", layers, rank, N_EMBD, 30 + rank);
            add_probes(f, layers, rank, N_EMBD);
            f.f32["glp.alpha_default"]  = 1.35f;
            f.str["glp.clamp"]          = clamp;
            f.str["glp.layer_biases"]   = rank == 1 ? "4:-0.75" : "4.0:-0.75,4.1:0.5";
            f.str["glp.content_sha256"] = hash_rows(f, { "direction", "probe" }, layers, rank);
            f.str["glp.probe_sha256"]   = hash_rows(f, { "probe" }, layers, rank);

            const common_glp_data data = load_ok(f, "v4 oblique");
            CHECK(!data.probes.empty() && data.content_sha256 == f.str["glp.content_sha256"], "v4 oblique hash");
            for (int layer : layers) {
                layer_edit e = make_edit(f, layer, rank, N_EMBD);
                e.relu = std::strcmp(clamp, "relu") == 0;
                for (int j = 0; j < rank; ++j) {
                    e.alpha[j] = (double) 1.35f;
                    e.bias[j]  = layer == 4 ? (j == 0 ? -0.75 : 0.5) : 0.0;
                }
                check_graph(backend, std::string("v4 oblique, clamp ") + clamp, data, layer, e, 1);
            }
        }
    }

    // alpha = 1 and b = w . mu_neg map mu_pos to mu_neg
    for (const char * clamp : { "none", "relu" }) {
        vec_file f = make_file(4, "project", { 4 }, 1, N_EMBD, 40);
        add_probes(f, { 4 }, 1, N_EMBD);
        const std::vector<float> & v = f.tensors.at("direction.4");
        const std::vector<float> & w = f.tensors.at("probe.4");
        const std::vector<float> mu_neg = random_input(41, N_EMBD);
        std::vector<float> mu_pos(N_EMBD);
        for (int i = 0; i < N_EMBD; ++i) {
            mu_pos[i] = mu_neg[i] + 3.0f * v[i];
        }
        char bias[64];
        std::snprintf(bias, sizeof(bias), "4:%.9g", dot(w.data(), mu_neg.data(), N_EMBD));
        f.str["glp.layer_biases"] = bias;
        f.str["glp.clamp"]        = clamp;

        const std::vector<float> y = run_graph(backend, load_ok(f, "mu_pos to mu_neg"), 4, mu_pos, N_EMBD, 1, 1);
        CHECK(max_abs_diff(y, std::vector<double>(mu_neg.begin(), mu_neg.end())) < 1e-4, "mu_pos is mapped to mu_neg");
    }

    // biases without probes
    {
        vec_file f = make_file(4, "project", { 4 }, 1, N_EMBD, 50);
        f.str["glp.layer_biases"] = "4:0.6";
        const common_glp_data data = load_ok(f, "v4 affine");
        CHECK(data.probes.empty() && data.biases[4] == 0.6f, "v4 affine");
        layer_edit e = make_edit(f, 4, 1, N_EMBD);
        e.bias[0] = (double) 0.6f;
        check_graph(backend, "v4 affine", data, 4, e, 1);
    }

    vec_file good = make_file(4, "project", layers, 2, N_EMBD, 60);
    add_probes(good, layers, 2, N_EMBD);
    good.str["glp.content_sha256"] = hash_rows(good, { "direction", "probe" }, layers, 2);
    good.str["glp.probe_sha256"]   = hash_rows(good, { "probe" }, layers, 2);
    load_ok(good, "v4 rank 2 with hashes");

    vec_file f = good;
    f.tensors["probe.4.1"][7] = std::nextafter(f.tensors["probe.4.1"][7], 100.0f);
    check_refused(f, "glp.content_sha256", "changed probe byte");
    f.str.erase("glp.content_sha256");
    check_refused(f, "glp.probe_sha256", "changed probe byte, probe hash only");
    f = good;
    f.tensors["direction.0"][3] = std::nextafter(f.tensors["direction.0"][3], 100.0f);
    check_refused(f, "glp.content_sha256", "changed direction byte");
    f = good;
    f.str["glp.content_sha256"] = hash_rows(good, { "direction" }, layers, 2);
    check_refused(f, "glp.content_sha256", "content hash without the probes");

    good.str.erase("glp.content_sha256");
    good.str.erase("glp.probe_sha256");

    f = good;
    for (float & v : f.tensors["probe.0"]) {
        v *= 1.01f;
    }
    check_refused(f, "biorthogonal", "probe gain is not 1");
    f = good;
    std::swap(f.tensors["probe.4"], f.tensors["probe.4.1"]);
    check_refused(f, "biorthogonal", "swapped probes");
    f = good;
    std::fill(f.tensors["probe.4"].begin(), f.tensors["probe.4"].end(), 0.0f);
    check_refused(f, "all zero", "zero probe");
    f = good;
    f.tensors["probe.4"][0] = std::numeric_limits<float>::infinity();
    check_refused(f, "non-finite", "non-finite probe");
    f = good;
    f.tensors.erase("probe.4");
    f.tensors.erase("probe.4.1");
    check_refused(f, "has no probe", "probes missing on one layer");
    f = good;
    f.tensors["probe.2"] = f.tensors["probe.0"];
    check_refused(f, "without a matching direction", "probe without direction");
    f = good;
    f.str["glp.mode"] = "add";
    check_refused(f, "require glp.mode = project", "probes in add mode");
    f = make_file(4, "project", layers, 2, N_EMBD);
    f.str["glp.probe_sha256"] = common_glp_sha256("", 0);
    check_refused(f, "no probe tensors", "probe hash without probes");

    f = good;
    f.str["glp.layer_biases"] = "4.0:0.5";
    check_refused(f, "no value for layer 4, direction 1", "biases of only one direction");
    f.str["glp.layer_biases"] = "3.0:0.5,3.1:0.5";
    check_refused(f, "names layer 3", "bias without direction");
    f.str["glp.layer_biases"] = "4.0:0.5,4.1:0.5,4.1:0.25";
    check_refused(f, "duplicate", "duplicate bias");
    f.str["glp.layer_biases"] = "4.0:0.5,4.1:inf";
    check_refused(f, "non-finite", "infinite bias");
    f.str["glp.layer_biases"] = "4.0=0.5";
    check_refused(f, "malformed", "malformed bias");
    f = make_file(4, "add", { 4 }, 1, N_EMBD);
    f.str["glp.layer_biases"] = "4:0.5";
    check_refused(f, "requires glp.mode = project", "biases in add mode");

    f = make_file(4, "project", { 4 }, 1, N_EMBD);
    add_probes(f, { 4 }, 1, N_EMBD, 2, 2.0f);
    CHECK(has_warning(load_ok(f, "large probe"), "large norm"), "a large probe norm is reported");
}

static void test_v4_streams(ggml_backend_t backend) {
    const int S = 4;
    const struct { const char * name; enum llama_cvec_stream_convention conv; } conventions[] = {
        { "single",     LLAMA_CVEC_STREAM_SINGLE     },
        { "mean",       LLAMA_CVEC_STREAM_MEAN       },
        { "per_stream", LLAMA_CVEC_STREAM_PER_STREAM },
        { "concat",     LLAMA_CVEC_STREAM_CONCAT     },
    };

    for (const auto & c : conventions) {
        const int width = c.conv == LLAMA_CVEC_STREAM_CONCAT ? S * N_EMBD : N_EMBD;
        for (const char * clamp : { "none", "relu" }) {
            vec_file f = make_file(4, "project", { 2 }, 2, width, 70);
            add_probes(f, { 2 }, 2, width, 71, 0.05f);
            f.str["glp.stream_convention"] = c.name;
            f.str["glp.clamp"]             = clamp;
            f.str["glp.layer_biases"]      = "2.0:0.2,2.1:-0.3";
            f.f32["glp.alpha_default"]     = 1.25f;

            const std::string what = std::string("streams ") + c.name + ", clamp " + clamp;
            const common_glp_data data = load_ok(f, what, load_params(S));
            CHECK(data.stream_convention == c.conv && data.width == width, what);

            layer_edit e = make_edit(f, 2, 2, width);
            e.conv  = c.conv;
            e.relu  = std::strcmp(clamp, "relu") == 0;
            e.alpha = { 1.25, 1.25 };
            e.bias  = { (double) 0.2f, (double) -0.3f };
            check_graph(backend, what, data, 2, e, S);

            if (c.conv == LLAMA_CVEC_STREAM_SINGLE) {
                const int T = 6;
                const std::vector<float> x = random_input(72, (size_t) N_EMBD * S * T);
                const std::vector<float> y = run_graph(backend, data, 2, x, N_EMBD, S, T);
                for (int t = 0; t < T; ++t) {
                    const size_t off = ((size_t) t * S + 1) * N_EMBD;
                    CHECK(std::memcmp(x.data() + off, y.data() + off, (size_t) (S - 1) * N_EMBD * sizeof(float)) == 0, "single keeps the other streams");
                }
            }
        }

        // on a model with one stream all conventions are the same edit
        vec_file f = make_file(4, "project", { 2 }, 1, N_EMBD, 73);
        f.str["glp.stream_convention"] = c.name;
        check_graph(backend, std::string("one stream, ") + c.name, load_ok(f, "one stream"), 2, make_edit(f, 2, 1, N_EMBD), 1);

        // wrong width
        vec_file bad = make_file(4, "project", { 2 }, 1, c.conv == LLAMA_CVEC_STREAM_CONCAT ? N_EMBD : S * N_EMBD, 74);
        bad.str["glp.stream_convention"] = c.name;
        check_refused(bad, "the vector width is", std::string("wrong width for ") + c.name, load_params(S));
    }

    vec_file f = make_file(4, "project", { 2 }, 1, S * N_EMBD, 75);
    check_refused(f, "glp.stream_convention is missing", "wide vector without convention", load_params(S));
    f = make_file(4, "project", { 2 }, 1, N_EMBD, 75);
    check_refused(f, "glp.stream_convention is missing", "version 4 without convention on a model with several streams", load_params(S));
    CHECK(load_ok(f, "one stream without convention").stream_convention == LLAMA_CVEC_STREAM_SINGLE, "one stream default");
    for (uint32_t version : { 1u, 2u, 3u }) {
        f.u32["glp.spec_version"] = version;
        CHECK(load_ok(f, "legacy file on several streams", load_params(S)).stream_convention == LLAMA_CVEC_STREAM_MEAN, "legacy default is mean");
    }
}

static void test_refusals() {
    const vec_file v1 = make_file(1, "project", { 0, 2 }, 1, N_EMBD, 80);
    const vec_file v4 = make_file(4, "project", { 0, 2 }, 1, N_EMBD, 80);
    vec_file f;

    f = v1; f.str["glp.mode"] = "steer";
    check_refused(f, "glp.mode 'steer'", "unknown mode");
    f = v1; f.str.erase("glp.mode");
    check_refused(f, "glp.mode is missing", "missing mode");

    f = v1; f.u32.erase("glp.spec_version");
    check_refused(f, "glp.spec_version is missing", "missing version");
    for (uint32_t version : { 0u, 5u }) {
        f = v1; f.u32["glp.spec_version"] = version;
        check_refused(f, "glp.spec_version " + std::to_string(version) + " is not supported", "unsupported version");
    }
    f = v1; f.u32.erase("glp.spec_version"); f.i32["glp.spec_version"] = -1;
    check_refused(f, "negative", "negative version");
    f = v1; f.u32.erase("glp.spec_version"); f.str["glp.spec_version"] = "1";
    check_refused(f, "glp.spec_version has type", "version with the wrong type");

    for (const char * hook : { "ffn_out_pre_residual", "attn_out_pre_residual", "hc_fold_pre_engram", "unknown_hook" }) {
        // direction.0 is present here, the file must be refused with and without it
        f = v4; f.str["glp.hook_point"] = hook;
        check_refused(f, std::string("glp.hook_point '") + hook + "'", "hook with direction.0");
        f.tensors.erase("direction.0");
        check_refused(f, std::string("glp.hook_point '") + hook + "'", "hook without direction.0");
    }
    f = v1; f.str["glp.hook_point"] = "hc_fold_pre_engram";
    check_refused(f, "requires glp.spec_version >= 3", "fold hook in version 1");
    f = v4; f.str.erase("glp.hook_point");
    check_refused(f, "glp.hook_point is missing", "version 4 without hook point");

    const vec_file rank2 = make_file(2, "project", { 2 }, 2, N_EMBD, 81);
    f = rank2; f.u32["glp.spec_version"] = 1;
    check_refused(f, "glp.rank > 1 requires glp.spec_version >= 2", "rank 2 in version 1");
    f = rank2; f.flag["glp.orthonormal"] = false;
    check_refused(f, "requires glp.orthonormal = true", "rank 2, orthonormal = false");
    f = rank2; f.flag.erase("glp.orthonormal");
    check_refused(f, "requires glp.orthonormal = true", "rank 2 without orthonormal");
    f = rank2;
    for (int i = 0; i < N_EMBD; ++i) {
        f.tensors["direction.2.1"][i] += 0.05f * f.tensors["direction.2"][i];
    }
    check_refused(f, "not orthonormal", "directions that are not orthogonal");
    f = rank2; f.tensors.erase("direction.2.1");
    check_refused(f, "layer 2 has no direction 1", "missing direction");
    f = rank2; f.tensors.erase("direction.2");
    check_refused(f, "layer 2 has no direction 0", "missing direction 0");
    f = rank2; f.u32["glp.rank"] = 1;
    check_refused(f, "outside of glp.rank", "more directions than the rank");
    f = rank2; f.u32["glp.rank"] = 0;
    check_refused(f, "glp.rank 0", "rank 0");

    f = v1; f.str["glp.dir_scales"] = "1.0";
    check_refused(f, "glp.dir_scales requires glp.spec_version >= 2", "direction scales in version 1");
    f = v1; f.str["glp.layer_scales"] = "2:1.0";
    check_refused(f, "glp.layer_scales requires glp.spec_version >= 2", "layer scales in version 1");
    const std::pair<const char *, const char *> v4_keys[] = {
        { "glp.clamp",              "relu"   },
        { "glp.stream_convention",  "single" },
        { "glp.layer_biases",       "2:0.5"  },
        { "glp.orientation_margin", "2:0.5"  },
        { "glp.probe_sha256",       "00"     },
        { "glp.layer_taus",         "2:0.5"  },
    };
    for (const auto & kv : v4_keys) {
        f = v1; f.u32["glp.spec_version"] = 3; f.str[kv.first] = kv.second;
        check_refused(f, std::string(kv.first) + " requires glp.spec_version >= 4", "version 4 key in version 3");
    }
    f = v1; f.u32["glp.spec_version"] = 3; f.f32["glp.clamp_tau"] = 0.5f;
    check_refused(f, "glp.clamp_tau requires glp.spec_version >= 4", "clamp_tau in version 3");
    f = v1; f.u32["glp.spec_version"] = 3; add_probes(f, { 0, 2 }, 1, N_EMBD);
    check_refused(f, "requires glp.spec_version >= 4", "probes in version 3");

    f = make_file(4, "add", { 2 }, 1, N_EMBD); f.str["glp.clamp"] = "relu";
    check_refused(f, "requires glp.mode = project", "relu in add mode");
    f = make_file(4, "add", { 2 }, 1, N_EMBD); f.f32["glp.clamp_tau"] = 0.5f;
    check_refused(f, "require glp.mode = project", "clamp_tau in add mode");
    f = v4; f.str["glp.clamp"] = "gelu";
    check_refused(f, "glp.clamp 'gelu'", "unknown clamp");
    f = v4; f.str["glp.stream_convention"] = "median";
    check_refused(f, "glp.stream_convention 'median'", "unknown stream convention");

    f = v1; f.f32["glp.alpha_default"] = std::numeric_limits<float>::infinity();
    check_refused(f, "glp.alpha_default is not finite", "infinite alpha");
    f = v1;
    for (float & v : f.tensors["direction.2"]) {
        v *= 1.01f;
    }
    check_refused(f, "not a unit vector", "direction that is not a unit vector");
    f = v1; std::fill(f.tensors["direction.2"].begin(), f.tensors["direction.2"].end(), 0.0f);
    check_refused(f, "not a unit vector", "zero direction");
    f = v1; f.tensors["direction.2"][5] = std::numeric_limits<float>::quiet_NaN();
    check_refused(f, "non-finite", "NaN in a direction");
    f = v1; f.tensors["direction.8"] = f.tensors["direction.2"];
    check_refused(f, "outside of the 8 layers", "layer outside of the model");
    for (const char * name : { "direction.x", "direction.02", "direction.2.0", "direction.-1", "direction.", "direction", "directions.2", "steer.2" }) {
        f = v1; f.tensors[name] = f.tensors["direction.2"];
        check_refused(f, std::string("tensor name '") + name + "'", "invalid tensor name");
    }
    f = v1; f.tensors["direction.2"].resize(N_EMBD / 2);
    check_refused(f, "the other tensors have", "different widths");
    f = v1; f.tensor_f16 = "direction.2";
    check_refused(f, "expected f32", "F16 direction");
    f = v1; f.tensor_2d = "direction.2";
    check_refused(f, "not 1-dimensional", "2D direction");
    f = v1; f.tensors.clear();
    check_refused(f, "no direction tensors", "no tensors");
}

static common_control_vector_load_info info_of(const std::string & path, float strength = 1.0f, bool explicit_scale = false) {
    common_control_vector_load_info info;
    info.strength       = strength;
    info.fname          = path;
    info.scale_explicit = explicit_scale;
    return info;
}

static vec_file make_native(int rank) {
    vec_file f;
    f.str["general.architecture"]      = "controlvector";
    f.i32["decensor.format_version"]   = 1;
    f.i32["decensor.n_embd"]           = N_EMBD;
    f.i32["controlvector.layer_count"] = N_LAYER;
    for (int il = 1; il <= 3; ++il) {
        f.tensors["direction." + std::to_string(il)] = random_input(90 + il, (size_t) N_EMBD * rank);
    }
    return f;
}

static void test_file_sets() {
    vec_file f_add_a = make_file(1, "add", { 0, 2 }, 1, N_EMBD, 91);
    f_add_a.f32["glp.alpha_default"] = 2.0f;
    const std::string project = make_file(1, "project", { 2 }, 1, N_EMBD, 90).write("project.gguf");
    const std::string add_a   = f_add_a.write("add_a.gguf");
    const std::string add_b   = make_file(1, "add", { 2, 3 }, 1, N_EMBD, 92).write("add_b.gguf");
    const std::string native  = make_native(1).write("native.gguf");

    auto load_set = [&](const std::vector<common_control_vector_load_info> & infos, common_glp_data & data, std::string & err, enum llama_cvec_mode mode = LLAMA_CVEC_MODE_ADD) {
        return common_glp_load_set(infos, mode, load_params(), data, err);
    };

    common_glp_data data;
    std::string err;

    CHECK(!load_set({ info_of(project), info_of(project) }, data, err) && err.find("cannot be combined") != std::string::npos, "two projections: " + err);
    CHECK(!load_set({ info_of(add_a),   info_of(project) }, data, err) && err.find("cannot be combined") != std::string::npos, "add + projection: " + err);
    CHECK(!load_set({ info_of(project), info_of(native)  }, data, err) && err.find("cannot be combined") != std::string::npos, "projection + native: " + err);
    CHECK(!load_set({ info_of(add_a),   info_of(native)  }, data, err, LLAMA_CVEC_MODE_PROJECT) && err.find("cannot be combined") != std::string::npos, "native projection: " + err);

    CHECK(load_set({ info_of(project) }, data, err) && data.alphas[2] == 1.0f, "one projection: " + err);
    CHECK(load_set({ info_of(add_a) }, data, err) && data.alphas[2] == 2.0f, "file strength: " + err);
    CHECK(load_set({ info_of(add_a, 0.5f, true) }, data, err) && data.alphas[2] == 0.5f, "strength of --control-vector-scaled: " + err);

    CHECK(load_set({ info_of(add_a), info_of(add_b, 0.5f, true), info_of(native) }, data, err), "additive files: " + err);
    const vec_file f_add_b  = make_file(1, "add", { 2, 3 }, 1, N_EMBD, 92);
    const vec_file f_native = make_native(1);
    double max_err = 0.0;
    for (int i = 0; i < N_EMBD; ++i) {
        const double l0 = 2.0 * f_add_a.tensors.at("direction.0")[i];
        const double l1 = f_native.tensors.at("direction.1")[i];
        const double l2 = 2.0 * f_add_a.tensors.at("direction.2")[i] + 0.5 * f_add_b.tensors.at("direction.2")[i] + f_native.tensors.at("direction.2")[i];
        max_err = std::max(max_err, std::fabs(l0 - data.directions[i]));
        max_err = std::max(max_err, std::fabs(l1 - data.directions[N_EMBD + i]));
        max_err = std::max(max_err, std::fabs(l2 - data.directions[2 * N_EMBD + i]));
    }
    CHECK(max_err < 1e-5 && data.mode == LLAMA_CVEC_MODE_ADD && data.n_active == 4, "additive files are summed per layer");

    // native files keep their own loader
    CHECK(!common_glp_is_glp_file(native), "a native file is not a GLP file");
    CHECK(!common_glp_is_glp_file(tmp_path("does_not_exist.gguf")), "a missing file is not a GLP file");
    const vec_file f2 = [] { vec_file f = make_native(2); f.tensor_2d = "direction.1"; f.tensors.erase("direction.2"); f.tensors.erase("direction.3"); return f; }();
    const std::string native_2d = f2.write("native_2d.gguf");
    CHECK(!common_glp_is_glp_file(native_2d), "a native rank-2 file is not a GLP file");
    const auto cvec = common_control_vector_load({ info_of(native_2d, 0.75f) }, N_LAYER, LLAMA_CVEC_MODE_PROJECT);
    CHECK(cvec.n_embd == N_EMBD && cvec.n_dir == 2 && cvec.scale == 0.75f && cvec.data == f2.tensors.at("direction.1"), "native rank-2 file loads as before");
    CHECK(!common_glp_load(native, load_params(), data, err), "the GLP loader refuses a native file");

    for (const std::string & path : { project, add_a, add_b, native, native_2d }) {
        std::remove(path.c_str());
    }
}

static void test_cache_salt() {
    const std::vector<int> layers = { 1, 3 };
    vec_file base = make_file(4, "project", layers, 2, N_EMBD, 95);
    add_probes(base, layers, 2, N_EMBD);
    base.str["glp.layer_biases"] = "1.0:0.5,1.1:0.25";
    base.str["glp.dir_scales"]   = "1.0,0.5";
    base.str["glp.layer_scales"] = "1:1.0";
    base.str["glp.clamp"]        = "relu";
    base.f32["glp.clamp_tau"]    = 0.1f;
    base.str["glp.layer_taus"]   = "1:0.2";

    std::map<std::string, std::string> salts;
    auto add = [&](const std::string & what, const std::string & salt) {
        CHECK(!salt.empty(), what + ": salt is set");
        for (const auto & it : salts) {
            CHECK(it.second != salt, "the salts of '" + it.first + "' and '" + what + "' must differ");
        }
        salts[what] = salt;
    };

    add("base", load_ok(base, "salt base").cache_salt);
    CHECK(load_ok(base, "salt base").cache_salt == salts["base"], "the salt is stable");

    vec_file f = base;
    add_probes(f, layers, 2, N_EMBD, 96);
    add("probe", load_ok(f, "salt probe").cache_salt);
    f = base; f.str["glp.layer_biases"] = "1.0:0.5,1.1:0.26";
    add("layer_biases", load_ok(f, "salt biases").cache_salt);
    f = base; f.str["glp.clamp"] = "none";
    add("clamp", load_ok(f, "salt clamp").cache_salt);
    f = base; f.f32["glp.clamp_tau"] = 0.2f;
    add("clamp_tau", load_ok(f, "salt clamp_tau").cache_salt);
    f = base; f.str["glp.layer_taus"] = "1:0.3";
    add("layer_taus", load_ok(f, "salt layer_taus").cache_salt);
    f = base; f.str["glp.dir_scales"] = "1.0,0.6";
    add("dir_scales", load_ok(f, "salt dir_scales").cache_salt);
    f = base; f.str["glp.layer_scales"] = "1:1.1";
    add("layer_scales", load_ok(f, "salt layer_scales").cache_salt);
    f = base; f.str["glp.stream_convention"] = "mean";
    add("stream_convention", load_ok(f, "salt stream_convention").cache_salt);
    f = base; f.f32["glp.alpha_default"] = 1.5f;
    add("alpha_default", load_ok(f, "salt alpha_default").cache_salt);

    common_glp_load_params p = load_params();
    p.alpha_explicit = true;
    p.alpha          = 0.7f;
    add("explicit alpha", load_ok(base, "salt explicit alpha", p).cache_salt);
    p = load_params();
    p.layer_end = 2;
    add("layer range", load_ok(base, "salt layer range", p).cache_salt);

    // same bytes on another layer
    f = make_file(4, "project", { 1 }, 1, N_EMBD, 97);
    const common_glp_data layer1 = load_ok(f, "salt layer 1");
    f.tensors["direction.2"] = f.tensors["direction.1"];
    f.tensors.erase("direction.1");
    const common_glp_data layer2 = load_ok(f, "salt layer 2");
    CHECK(layer1.content_sha256 == layer2.content_sha256, "the content hash does not cover the layer number");
    add("layer 1", layer1.cache_salt);
    add("layer 2", layer2.cache_salt);
}

//
// generated model: layer mapping, no-op and the C API
//

static const uint32_t MODEL_VOCAB = 128;
static const uint32_t MODEL_EMBD  = 128;
static const uint32_t MODEL_LAYER = 4;
static const int      MODEL_TOKENS = 12;

static void set_tensor_data(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 rng((uint32_t) std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> nd(0.0f, 0.1f);
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    std::vector<float> tmp(ggml_nelements(tensor));
    for (float & v : tmp) {
        v = nd(rng);
    }
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static llama_model * make_model() {
    const llm_arch arch = LLM_ARCH_LLAMA;
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer w(arch, meta);
        w.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(arch));
        w.add_kv(LLM_KV_VOCAB_SIZE,                  MODEL_VOCAB);
        w.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(256));
        w.add_kv(LLM_KV_EMBEDDING_LENGTH,            MODEL_EMBD);
        w.add_kv(LLM_KV_BLOCK_COUNT,                 MODEL_LAYER);
        w.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(256));
        w.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        w.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        w.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        std::vector<std::string> tokens(MODEL_VOCAB);
        for (uint32_t i = 0; i < MODEL_VOCAB; ++i) {
            tokens[i] = "tok_" + std::to_string(i);
        }
        w.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        w.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
        w.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(MODEL_VOCAB, 0.0f));
    }
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;
    llama_model * model = llama_model_init_from_user(meta, set_tensor_data, nullptr, mp);
    gguf_free(meta);
    return model;
}

struct model_run {
    std::map<int, std::vector<float>> l_out;
    std::vector<float> logits;

    bool operator==(const model_run & other) const {
        // bit-identical, also for the sign of zero
        auto same = [](const std::vector<float> & a, const std::vector<float> & b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        if (!same(logits, other.logits) || l_out.size() != other.l_out.size()) {
            return false;
        }
        return std::all_of(l_out.begin(), l_out.end(), [&](const auto & it) {
            const auto found = other.l_out.find(it.first);
            return found != other.l_out.end() && same(it.second, found->second);
        });
    }
};

static bool capture_l_out(ggml_tensor * t, bool ask, void * user_data) {
    if (std::strncmp(t->name, "l_out-", 6) != 0) {
        return false;
    }
    if (!ask) {
        std::vector<float> & dst = static_cast<model_run *>(user_data)->l_out[std::atoi(t->name + 6)];
        dst.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, dst.data(), 0, ggml_nbytes(t));
    }
    return true;
}

static model_run run_model(llama_model * model, const std::function<void(llama_context *)> & setup) {
    model_run out;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = 256;
    cp.n_batch           = 64;
    cp.n_ubatch          = 64;
    cp.n_seq_max         = 1;
    cp.n_threads         = 2;
    cp.n_threads_batch   = 2;
    cp.cb_eval           = capture_l_out;
    cp.cb_eval_user_data = &out;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx != nullptr, "create context");
    if (ctx == nullptr) {
        return out;
    }

    setup(ctx);

    llama_batch batch = llama_batch_init(MODEL_TOKENS, 0, 1);
    batch.n_tokens = MODEL_TOKENS;
    for (int i = 0; i < MODEL_TOKENS; ++i) {
        batch.token[i]     = (llama_token) ((i * 37 + 5) % MODEL_VOCAB);
        batch.pos[i]       = i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }
    CHECK(llama_decode(ctx, batch) == 0, "decode");
    llama_batch_free(batch);

    const float * logits = llama_get_logits(ctx);
    out.logits.assign(logits, logits + (size_t) MODEL_TOKENS * MODEL_VOCAB);
    llama_free(ctx);
    return out;
}

static void test_model() {
    llama_model * model = make_model();
    CHECK(model != nullptr, "create model");
    if (model == nullptr) {
        return;
    }
    CHECK(llama_model_n_residual_streams(model) == 1, "a llama model has one residual stream");

    common_glp_load_params p;
    p.n_layer = (int32_t) MODEL_LAYER;
    p.n_embd  = (int32_t) MODEL_EMBD;

    auto apply = [&](const vec_file & f, const common_glp_load_params & lp) {
        const common_glp_data data = load_ok(f, "model vector", lp);
        return [data](llama_context * ctx) { CHECK(common_glp_apply(ctx, data), "apply"); };
    };
    auto same_layer = [](const model_run & a, const model_run & b, int il) {
        const auto & x = a.l_out.at(il);
        const auto & y = b.l_out.at(il);
        return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
    };

    const model_run base = run_model(model, [](llama_context *) {});
    bool captured = base.l_out.size() == MODEL_LAYER;
    for (const auto & it : base.l_out) {
        captured = captured && it.second.size() == (size_t) MODEL_TOKENS * MODEL_EMBD;
    }
    CHECK(captured, "all layer outputs are captured");
    if (!captured) {
        llama_model_free(model);
        return;
    }
    CHECK(run_model(model, [](llama_context *) {}) == base, "the model is deterministic");

    // direction.N edits the output of layer N and nothing before it
    for (int layer : { 0, 2, 3 }) {
        vec_file f = make_file(1, "project", { layer }, 1, MODEL_EMBD, 200 + layer);
        const model_run run = run_model(model, apply(f, p));

        for (int il = 0; il < layer; ++il) {
            CHECK(same_layer(run, base, il), "layers before the vector are not edited");
        }
        const double err = max_abs_diff(run.l_out.at(layer), reference_f64(make_edit(f, layer, 1, MODEL_EMBD), base.l_out.at(layer), MODEL_EMBD, 1, MODEL_TOKENS));
        CHECK(err < 1e-4, "direction." + std::to_string(layer) + " projects layer " + std::to_string(layer) + ": max_err=" + std::to_string(err));
        CHECK(!same_layer(run, base, layer), "the layer is edited");
        CHECK(run.logits != base.logits, "the edit reaches the logits");

        common_glp_load_params zero = p;
        zero.alpha_explicit = true;
        zero.alpha          = 0.0f;
        CHECK(run_model(model, apply(f, zero)) == base, "alpha 0 is bit-identical to no vector");
    }

    // rank 2, probes, biases and relu through the C API
    {
        vec_file f = make_file(4, "project", { 0 }, 2, MODEL_EMBD, 210);
        add_probes(f, { 0 }, 2, MODEL_EMBD);
        f.str["glp.clamp"]        = "relu";
        f.str["glp.layer_biases"] = "0.0:-0.5,0.1:0.01";
        layer_edit e = make_edit(f, 0, 2, MODEL_EMBD);
        e.relu = true;
        e.bias = { -0.5, (double) 0.01f };
        const model_run run = run_model(model, apply(f, p));
        CHECK(max_abs_diff(run.l_out.at(0), reference_f64(e, base.l_out.at(0), MODEL_EMBD, 1, MODEL_TOKENS)) < 1e-4, "v4 vector at layer 0");
        CHECK(!same_layer(run, base, 0), "v4 vector edits layer 0");
    }

    // additive, rank 2: the scaled directions are summed
    {
        vec_file f = make_file(2, "add", { 0 }, 2, MODEL_EMBD, 220);
        f.f32["glp.alpha_default"] = 2.0f;
        f.str["glp.dir_scales"]    = "1.0,-0.5";
        const model_run run = run_model(model, apply(f, p));
        std::vector<double> ref(base.l_out.at(0).begin(), base.l_out.at(0).end());
        for (size_t i = 0; i < ref.size(); ++i) {
            ref[i] += 2.0 * f.tensors.at("direction.0")[i % MODEL_EMBD] - 1.0 * f.tensors.at("direction.0.1")[i % MODEL_EMBD];
        }
        CHECK(max_abs_diff(run.l_out.at(0), ref) < 1e-4, "additive vector at layer 0");
    }

    // the native API is unchanged, also after a GLP vector was active in the same context
    const std::vector<float> native_dirs = random_input(230, (size_t) MODEL_EMBD * (MODEL_LAYER - 1));
    auto apply_native = [&](llama_context * ctx, enum llama_cvec_mode mode) {
        CHECK(llama_set_adapter_cvec_ex(ctx, native_dirs.data(), native_dirs.size(), (int32_t) MODEL_EMBD, 1, 1, (int32_t) MODEL_LAYER, mode, 1.0f) == 0, "native vector");
    };
    const auto glp = apply(make_file(4, "project", { 0, 2 }, 1, MODEL_EMBD, 231), p);
    for (enum llama_cvec_mode mode : { LLAMA_CVEC_MODE_ADD, LLAMA_CVEC_MODE_PROJECT }) {
        const model_run native = run_model(model, [&](llama_context * ctx) { apply_native(ctx, mode); });
        CHECK(same_layer(native, base, 0) && !same_layer(native, base, 1), "a native vector starts at layer 1");
        const model_run after = run_model(model, [&](llama_context * ctx) { glp(ctx); apply_native(ctx, mode); });
        CHECK(after == native, "a native vector fully replaces a GLP vector");
    }
    const model_run only_glp         = run_model(model, glp);
    const model_run glp_after_native = run_model(model, [&](llama_context * ctx) { apply_native(ctx, LLAMA_CVEC_MODE_PROJECT); glp(ctx); });
    CHECK(glp_after_native == only_glp, "a GLP vector fully replaces a native vector");
    const model_run cleared = run_model(model, [&](llama_context * ctx) {
        glp(ctx);
        CHECK(llama_set_adapter_cvec_glp(ctx, nullptr) == 0, "clear");
    });
    CHECK(cleared == base, "clearing restores the model");

    // invalid parameters are refused and keep the current vector
    {
        const model_run run = run_model(model, [&](llama_context * ctx) {
            glp(ctx);

            const std::vector<float>   dirs(2 * MODEL_EMBD * MODEL_LAYER, 0.1f);
            const std::vector<float>   alphas(MODEL_LAYER, 1.0f);
            const std::vector<uint8_t> mask(MODEL_LAYER, 1);

            llama_cvec_glp_params good = {};
            good.directions        = dirs.data();
            good.alphas            = alphas.data();
            good.layer_mask        = mask.data();
            good.width             = (int32_t) MODEL_EMBD;
            good.n_dir             = 1;
            good.n_layer           = (int32_t) MODEL_LAYER;
            good.il_start          = 0;
            good.il_end            = (int32_t) MODEL_LAYER - 1;
            good.mode              = LLAMA_CVEC_MODE_PROJECT;
            good.stream_convention = LLAMA_CVEC_STREAM_SINGLE;

            llama_cvec_glp_params bad = good;
            bad.width = 2 * (int32_t) MODEL_EMBD;
            CHECK(llama_set_adapter_cvec_glp(ctx, &bad) != 0, "wrong width");
            bad = good;
            bad.n_layer = (int32_t) MODEL_LAYER + 1;
            CHECK(llama_set_adapter_cvec_glp(ctx, &bad) != 0, "too many layers");
            bad = good;
            bad.directions = nullptr;
            CHECK(llama_set_adapter_cvec_glp(ctx, &bad) != 0, "no directions");
            bad = good;
            bad.il_start = -1;
            CHECK(llama_set_adapter_cvec_glp(ctx, &bad) != 0, "negative layer");
            bad = good;
            bad.mode   = LLAMA_CVEC_MODE_ADD;
            bad.probes = dirs.data();
            CHECK(llama_set_adapter_cvec_glp(ctx, &bad) != 0, "probes in add mode");
        });
        CHECK(run == only_glp, "refused parameters keep the current vector");
    }

    llama_model_free(model);
}

//
// --decensor in presets
//

static common_params parse_args(std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto & arg : args) {
        argv.push_back(&arg[0]);
    }
    common_params params;
    CHECK(common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER), "parse the arguments of a preset");
    return params;
}

static common_params parse_preset(const common_preset & preset) {
    return parse_args(preset.to_args("llama-server"));
}

static void test_presets() {
    for (const char * name : { "LLAMA_ARG_DECENSOR", "LLAMA_ARG_DECENSOR_STRENGTH", "LLAMA_ARG_CVEC_MODE", "LLAMA_DECENSOR_CACHE", "LLAMA_DECENSOR_REPO" }) {
        unsetenv(name);
    }

    const std::string ini = tmp_path("presets.ini");
    {
        std::ofstream out(ini);
        out << "[*]\n"
               "decensor = auto\n"
               "[m1]\nmodel = m1.gguf\n"
               "[m2]\nmodel = m2.gguf\ndecensor = off\n"
               "[m3]\nmodel = m3.gguf\ndecensor = /path/to/vec.gguf\ndecensor-strength = 1.35\n"
               "[m4]\nmodel = m4.gguf\ndecensor = \n"
               "[m5]\nmodel = m5.gguf\ndecensor = True\n"
               "[m6]\nmodel = m6.gguf\ndecensor = /path/to/glp.gguf\n"
               "[m7]\nmodel = m7.gguf\nauto-decensor = OFF\n";
    }

    const common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
    common_preset global;
    const common_presets sections = ctx.load_from_ini(ini, global);
    const common_presets presets  = ctx.cascade(global, sections);
    std::remove(ini.c_str());

    std::string value;
    CHECK(presets.size() == 7, "all sections are loaded");
    CHECK(presets.at("m1").get_option("LLAMA_ARG_DECENSOR", value) && value == "auto", "m1 inherits the global section");
    CHECK(presets.at("m4").get_option("LLAMA_ARG_DECENSOR", value) && value == "auto", "an empty value is the bare option");
    CHECK(!sections.at("m1").get_option("LLAMA_ARG_DECENSOR", value), "m1 has no setting of its own");

    CHECK(parse_preset(presets.at("m1")).decensor_spec == "auto", "m1");
    CHECK(parse_preset(presets.at("m2")).decensor_spec.empty(), "m2");
    const common_params m3 = parse_preset(presets.at("m3"));
    CHECK(m3.decensor_spec == "/path/to/vec.gguf" && m3.decensor_strength == 1.35f && m3.decensor_strength_explicit, "m3");
    CHECK(parse_preset(presets.at("m4")).decensor_spec == "auto", "m4");
    CHECK(parse_preset(presets.at("m5")).decensor_spec == "auto", "m5");
    const common_params m6 = parse_preset(presets.at("m6"));
    CHECK(m6.decensor_spec == "/path/to/glp.gguf" && !m6.decensor_strength_explicit, "m6 uses the strength of the file");
    CHECK(parse_preset(presets.at("m7")).decensor_spec.empty(), "m7");

    // written with the last name of an option, the longer one
    const std::vector<std::string> args = presets.at("m3").to_args("llama-server");
    CHECK(std::count(args.begin(), args.end(), "--auto-decensor") == 1 && std::count(args.begin(), args.end(), "--auto-decensor-strength") == 1, "to_args uses the last name");
    const std::string text = presets.at("m3").to_ini();
    CHECK(text.find("\nauto-decensor = /path/to/vec.gguf\n") != std::string::npos && text.find("\nauto-decensor-strength = 1.35\n") != std::string::npos, "to_ini uses the last name");

    // an empty value that did not come from an INI file
    common_preset empty;
    empty.set_option(ctx, "LLAMA_ARG_DECENSOR", "");
    empty.set_option(ctx, "LLAMA_ARG_MODEL", "m.gguf");
    CHECK(parse_preset(empty).decensor_spec == "auto", "to_args writes the default of an empty option");

    // router command lines
    auto router_args = [&](std::vector<std::string> list) {
        std::vector<char *> argv;
        for (auto & arg : list) {
            argv.push_back(&arg[0]);
        }
        common_preset preset = ctx.load_from_args((int) argv.size(), argv.data());
        preset.unset_option("LLAMA_ARG_MODELS_PRESET");
        return preset;
    };
    auto merged = [&](const char * name, const common_preset & router) {
        common_preset preset = presets.at(name);
        preset.merge_router_args(router, sections.at(name).get_option("LLAMA_ARG_DECENSOR", value));
        return parse_preset(preset);
    };

    const common_preset bare = router_args({ "llama-server", "--decensor", "--models-preset", "foo.ini" });
    CHECK(bare.get_option("LLAMA_ARG_DECENSOR", value) && value == "auto", "bare --decensor before another option");
    CHECK(merged("m1", bare).decensor_spec == "auto", "bare router option reaches m1");
    CHECK(merged("m2", bare).decensor_spec.empty(), "bare router option keeps decensor = off");
    const common_params m3_bare = merged("m3", bare);
    CHECK(m3_bare.decensor_spec == "/path/to/vec.gguf" && m3_bare.decensor_strength == 1.35f, "bare router option keeps the map of m3");

    const common_preset scaled = router_args({ "llama-server", "--models-preset", "foo.ini", "--decensor", "--decensor-strength", "0.8", "--decensor-dir", "/tmp/maps" });
    const common_params m1_scaled = merged("m1", scaled);
    CHECK(m1_scaled.decensor_spec == "auto" && m1_scaled.decensor_strength == 0.8f && m1_scaled.decensor_strength_explicit && m1_scaled.decensor_dir == "/tmp/maps", "router options reach m1");
    const common_params m3_scaled = merged("m3", scaled);
    CHECK(m3_scaled.decensor_spec == "/path/to/vec.gguf" && m3_scaled.decensor_strength == 1.35f && m3_scaled.decensor_dir == "/tmp/maps", "m3 keeps its map and strength");
    const common_params m6_scaled = merged("m6", scaled);
    CHECK(m6_scaled.decensor_spec == "/path/to/glp.gguf" && !m6_scaled.decensor_strength_explicit, "m6 keeps the strength of its file");

    CHECK(merged("m3", router_args({ "llama-server", "--decensor", "off" })).decensor_spec.empty(), "router off wins over a map");
    CHECK(merged("m2", router_args({ "llama-server", "--decensor", "/path/to/other.gguf" })).decensor_spec == "/path/to/other.gguf", "a router map wins");
    CHECK(merged("m3", router_args({ "llama-server", "--decensor-strength", "0.8" })).decensor_strength == 0.8f, "a router strength alone wins");

    // specification
    for (const char * spec : { "off", "OFF", "None", "0", "False", "no" }) {
        CHECK(common_decensor_spec_is_off(spec) && !common_decensor_spec_is_auto(spec) && !common_decensor_spec_is_local_file(spec), std::string("off: ") + spec);
        CHECK(parse_args({ "llama-server", "-m", "m.gguf", "--decensor", spec }).decensor_spec.empty(), std::string("--decensor ") + spec);
    }
    for (const char * spec : { "auto", "Auto", "ON", "1", "TRUE", "yes" }) {
        CHECK(common_decensor_spec_is_auto(spec) && !common_decensor_spec_is_off(spec) && !common_decensor_spec_is_local_file(spec), std::string("auto: ") + spec);
        CHECK(parse_args({ "llama-server", "-m", "m.gguf", "--decensor", spec }).decensor_spec == "auto", std::string("--decensor ") + spec);
    }
    for (const char * spec : { "", "pull", "pull:qwen", "hf:owner/repo:file.gguf" }) {
        CHECK(!common_decensor_spec_is_local_file(spec), std::string("not a local file: ") + spec);
    }

    bool thrown = false;
    try {
        common_decensor_require_local_file(tmp_path("does_not_exist.gguf"));
    } catch (const std::exception &) {
        thrown = true;
    }
    CHECK(thrown, "a missing map file is an error");
    thrown = false;
    try {
        common_decensor_require_local_file("auto");
        common_decensor_require_local_file("hf:owner/repo:file.gguf");
    } catch (const std::exception &) {
        thrown = true;
    }
    CHECK(!thrown, "only local files are checked");

    // explicit strength of control vectors
    const common_params cvec = parse_args({ "llama-server", "-m", "m.gguf", "--control-vector", "a.gguf", "--control-vector-scaled", "b.gguf:0.5" });
    CHECK(cvec.control_vectors.size() == 2 && !cvec.control_vectors[0].scale_explicit && cvec.control_vectors[1].scale_explicit, "explicit strength of control vectors");
}

int main() {
    llama_backend_init();
    ggml_backend_load_all();

    std::vector<std::pair<std::string, ggml_backend_t>> backends;
    if (ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)) {
        backends.push_back({ "CPU", cpu });
    }
    if (ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA")) {
        if (ggml_backend_reg_dev_count(reg) > 0) {
            if (ggml_backend_t cuda = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr)) {
                backends.push_back({ "CUDA", cuda });
            }
        }
    }
    CHECK(!backends.empty(), "at least the CPU backend is available");

    auto run = [](const std::string & name, const std::function<void()> & test) {
        const int before = g_failures;
        test();
        std::printf("[%s] %s\n", g_failures == before ? "PASS" : "FAIL", name.c_str());
    };

    run("sha256", test_sha256);
    for (auto & it : backends) {
        run(it.first + ": v1",                [&] { test_v1(it.second); });
        run(it.first + ": v2 rank-k",         [&] { test_v2(it.second); });
        run(it.first + ": v4 clamp",          [&] { test_v4_clamp(it.second); });
        run(it.first + ": v4 oblique",        [&] { test_v4_oblique(it.second); });
        run(it.first + ": v4 streams",        [&] { test_v4_streams(it.second); });
        ggml_backend_free(it.second);
    }
    run("refusals",              test_refusals);
    run("file sets and native",  test_file_sets);
    run("cache salt",            test_cache_salt);
    run("generated model",       test_model);
    run("presets",               test_presets);

    llama_backend_free();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d of %d checks\n", g_failures, g_checks);
        return 1;
    }
    std::printf("ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
