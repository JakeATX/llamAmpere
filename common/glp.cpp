#include "glp.h"

#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

constexpr uint32_t GLP_SPEC_VERSION_MAX = 4;
constexpr double   GLP_TOLERANCE        = 1e-3; // unit norm, orthonormality and biorthogonality
constexpr double   GLP_PROBE_NORM_WARN  = 4.0;

const char * const GLP_HOOK_RESIDUAL = "residual_stream_post_layer";

//
// SHA-256 (FIPS 180-4)
//

struct sha256_hasher {
    uint32_t h[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    uint8_t  block[64] = {};
    size_t   n_block   = 0;
    uint64_t n_total   = 0;

    static uint32_t rotr(uint32_t x, int n) {
        return (x >> n) | (x << (32 - n));
    }

    void compress(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t) p[4*i] << 24 | (uint32_t) p[4*i + 1] << 16 | (uint32_t) p[4*i + 2] << 8 | (uint32_t) p[4*i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15],  7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>  3);
            const uint32_t s1 = rotr(w[i -  2], 17) ^ rotr(w[i -  2], 19) ^ (w[i -  2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t v[8];
        std::memcpy(v, h, sizeof(v));
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const uint32_t t1 = v[7] + s1 + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
            const uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const uint32_t t2 = s0 + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            v[7] = v[6];
            v[6] = v[5];
            v[5] = v[4];
            v[4] = v[3] + t1;
            v[3] = v[2];
            v[2] = v[1];
            v[1] = v[0];
            v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) {
            h[i] += v[i];
        }
    }

    void update(const void * data, size_t size) {
        const uint8_t * p = (const uint8_t *) data;
        n_total += size;
        while (size > 0) {
            const size_t n = std::min(size, sizeof(block) - n_block);
            std::memcpy(block + n_block, p, n);
            n_block += n;
            p       += n;
            size    -= n;
            if (n_block == sizeof(block)) {
                compress(block);
                n_block = 0;
            }
        }
    }

    std::string finish() {
        const uint64_t n_bits = n_total * 8;

        const uint8_t one  = 0x80;
        const uint8_t zero = 0x00;
        update(&one, 1);
        while (n_block != 56) {
            update(&zero, 1);
        }
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) {
            len[i] = (uint8_t) (n_bits >> (56 - 8*i));
        }
        update(len, sizeof(len));

        static const char * digits = "0123456789abcdef";
        std::string out;
        for (uint32_t word : h) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out += digits[(word >> shift) & 0xf];
            }
        }
        return out;
    }
};

//
// metadata
//

struct gguf_file {
    ggml_context * ctx  = nullptr;
    gguf_context * gguf = nullptr;

    gguf_file(const std::string & fname, bool load_data) {
        gguf_init_params params = {
            /*.no_alloc =*/ !load_data,
            /*.ctx      =*/ load_data ? &ctx : nullptr,
        };
        gguf = gguf_init_from_file(fname.c_str(), params);
    }

    ~gguf_file() {
        gguf_free(gguf);
        ggml_free(ctx);
    }

    gguf_file(const gguf_file &) = delete;
    gguf_file & operator=(const gguf_file &) = delete;

    int64_t find(const char * key) const {
        return gguf_find_key(gguf, key);
    }

    bool has(const char * key) const {
        return find(key) >= 0;
    }

    int64_t find_typed(const char * key, gguf_type type) const {
        const int64_t id = find(key);
        if (id >= 0 && gguf_get_kv_type(gguf, id) != type) {
            throw std::runtime_error(string_format("%s has type %s, expected %s",
                    key, gguf_type_name(gguf_get_kv_type(gguf, id)), gguf_type_name(type)));
        }
        return id;
    }

    bool get(const char * key, uint32_t & value) const {
        const int64_t id = find(key);
        if (id >= 0 && gguf_get_kv_type(gguf, id) == GGUF_TYPE_INT32) {
            // some writers store counts as int32
            const int32_t v = gguf_get_val_i32(gguf, id);
            if (v < 0) {
                throw std::runtime_error(string_format("%s is negative (%d)", key, v));
            }
            value = (uint32_t) v;
            return true;
        }
        if (find_typed(key, GGUF_TYPE_UINT32) < 0) {
            return false;
        }
        value = gguf_get_val_u32(gguf, id);
        return true;
    }

    bool get(const char * key, float & value) const {
        const int64_t id = find_typed(key, GGUF_TYPE_FLOAT32);
        if (id < 0) {
            return false;
        }
        value = gguf_get_val_f32(gguf, id);
        if (!std::isfinite(value)) {
            throw std::runtime_error(string_format("%s is not finite", key));
        }
        return true;
    }

    bool get(const char * key, bool & value) const {
        const int64_t id = find_typed(key, GGUF_TYPE_BOOL);
        if (id < 0) {
            return false;
        }
        value = gguf_get_val_bool(gguf, id);
        return true;
    }

    bool get(const char * key, std::string & value) const {
        const int64_t id = find_typed(key, GGUF_TYPE_STRING);
        if (id < 0) {
            return false;
        }
        value = gguf_get_val_str(gguf, id);
        return true;
    }
};

// decimal digits only, without leading zeros, so that every index has one spelling
bool parse_index(const std::string & s, int32_t & value) {
    if (s.empty() || s.size() > 4 || (s.size() > 1 && s[0] == '0')) {
        return false;
    }
    value = 0;
    for (char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
        value = value * 10 + (c - '0');
    }
    return true;
}

// "<L>" -> (L, -1), "<L>.<j>" -> (L, j)
bool parse_coord(const std::string & s, int32_t & layer, int32_t & dir) {
    const size_t dot = s.find('.');
    if (dot == std::string::npos) {
        dir = -1;
        return parse_index(s, layer);
    }
    return parse_index(s.substr(0, dot), layer) && parse_index(s.substr(dot + 1), dir);
}

float parse_float(const char * key, const std::string & text) {
    std::istringstream ss(text);
    ss.imbue(std::locale::classic());
    double value = 0.0;
    ss >> value;
    const bool parsed = !ss.fail();
    ss >> std::ws;
    if (!parsed || !ss.eof() || !std::isfinite((float) value)) {
        throw std::runtime_error(string_format("%s has an invalid or non-finite number '%s'", key, text.c_str()));
    }
    return (float) value;
}

std::vector<std::string> split_list(const std::string & text) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        const size_t comma = text.find(',', start);
        out.push_back(string_strip(text.substr(start, comma == std::string::npos ? std::string::npos : comma - start)));
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return out;
}

using glp_coord  = std::pair<int32_t, int32_t>; // (layer, direction)
using glp_values = std::map<glp_coord, float>;

enum glp_list_kind {
    GLP_LIST_LAYER, // "L:v" only, stored as direction 0
    GLP_LIST_ROW,   // "L:v" for rank 1, "L.j:v" for rank k
    GLP_LIST_BOTH,  // both spellings, "L:v" sets all directions of the layer
};

glp_values parse_layer_list(const char * key, const std::string & text, glp_list_kind kind, int32_t rank, const std::set<int32_t> & layers) {
    glp_values out;
    for (const std::string & item : split_list(text)) {
        const size_t colon = item.find(':');
        int32_t layer = -1;
        int32_t dir   = -1;
        if (colon == std::string::npos || !parse_coord(string_strip(item.substr(0, colon)), layer, dir)) {
            throw std::runtime_error(string_format("%s has a malformed entry '%s'", key, item.c_str()));
        }
        const float value = parse_float(key, item.substr(colon + 1));

        if (layers.find(layer) == layers.end()) {
            throw std::runtime_error(string_format("%s names layer %d, which has no direction tensor", key, layer));
        }
        if ((dir >= 0 && (kind == GLP_LIST_LAYER || (kind == GLP_LIST_ROW && rank == 1))) ||
            (dir <  0 && kind == GLP_LIST_ROW && rank > 1)) {
            throw std::runtime_error(string_format("%s entry '%s' does not have the form %s:value",
                    key, item.c_str(), dir < 0 ? "layer.direction" : "layer"));
        }
        if (dir >= rank) {
            throw std::runtime_error(string_format("%s entry '%s' is outside of glp.rank = %d", key, item.c_str(), rank));
        }

        const int32_t j0 = std::max(dir, 0);
        const int32_t j1 = dir < 0 && kind == GLP_LIST_BOTH ? rank - 1 : j0;
        for (int32_t j = j0; j <= j1; ++j) {
            if (!out.emplace(glp_coord(layer, j), value).second) {
                throw std::runtime_error(string_format("%s has a duplicate entry '%s'", key, item.c_str()));
            }
        }
    }
    return out;
}

double dot_f64(const float * a, const float * b, int32_t n) {
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sum += (double) a[i] * (double) b[i];
    }
    return sum;
}

// max |A B^T - I| over the rows of a layer
double max_identity_error(const float * a, const float * b, int32_t width, int32_t rank) {
    double err = 0.0;
    for (int32_t i = 0; i < rank; ++i) {
        for (int32_t j = 0; j < rank; ++j) {
            const double dot = dot_f64(a + (size_t) i * width, b + (size_t) j * width, width);
            err = std::max(err, std::fabs(dot - (i == j ? 1.0 : 0.0)));
        }
    }
    return err;
}

const char * stream_convention_name(enum llama_cvec_stream_convention conv) {
    switch (conv) {
        case LLAMA_CVEC_STREAM_PER_STREAM: return "per_stream";
        case LLAMA_CVEC_STREAM_SINGLE:     return "single";
        case LLAMA_CVEC_STREAM_MEAN:       return "mean";
        case LLAMA_CVEC_STREAM_CONCAT:     return "concat";
    }
    return "unknown";
}

void require_version(const char * what, uint32_t version, uint32_t needed) {
    if (version < needed) {
        throw std::runtime_error(string_format("%s requires glp.spec_version >= %u (the file has %u)", what, needed, version));
    }
}

void append_values(std::ostringstream & ss, const char * name, const std::vector<float> & values) {
    ss << ';' << name << '=';
    for (float v : values) {
        ss << v << ',';
    }
}

void glp_load(const std::string & fname, const common_glp_load_params & params, common_glp_data & out) {
    if (params.n_embd <= 0 || params.n_streams <= 0) {
        throw std::runtime_error("the hidden size of the model is unknown");
    }

    const gguf_file file(fname, true);
    if (file.gguf == nullptr) {
        throw std::runtime_error("failed to read the GGUF file");
    }

    //
    // version, mode, hook point
    //

    uint32_t version = 0;
    if (!file.get("glp.spec_version", version)) {
        throw std::runtime_error("glp.spec_version is missing");
    }
    if (version < 1 || version > GLP_SPEC_VERSION_MAX) {
        throw std::runtime_error(string_format("glp.spec_version %u is not supported (1 to %u)", version, GLP_SPEC_VERSION_MAX));
    }
    out.spec_version = version;

    for (const char * key : { "glp.dir_scales", "glp.layer_scales" }) {
        if (file.has(key)) {
            require_version(key, version, 2);
        }
    }
    for (const char * key : { "glp.clamp", "glp.stream_convention", "glp.layer_biases", "glp.orientation_margin",
                              "glp.probe_sha256", "glp.clamp_tau", "glp.layer_taus" }) {
        if (file.has(key)) {
            require_version(key, version, 4);
        }
    }

    std::string mode;
    if (!file.get("glp.mode", mode)) {
        throw std::runtime_error("glp.mode is missing");
    }
    if (mode != "project" && mode != "add") {
        throw std::runtime_error("glp.mode '" + mode + "' is not supported (project, add)");
    }
    const bool is_project = mode == "project";

    out.hook_point = GLP_HOOK_RESIDUAL;
    if (!file.get("glp.hook_point", out.hook_point) && version >= 3) {
        throw std::runtime_error(string_format("glp.hook_point is missing (required for glp.spec_version %u)", version));
    }
    if (out.hook_point == "hc_fold_pre_engram") {
        require_version("glp.hook_point 'hc_fold_pre_engram'", version, 3);
        throw std::runtime_error("glp.hook_point 'hc_fold_pre_engram' is not supported: the paired attention output writer cannot be steered, "
                                 "and the fold alone would apply a weaker edit than the file describes");
    }
    if (out.hook_point == "ffn_out_pre_residual" || out.hook_point == "attn_out_pre_residual") {
        throw std::runtime_error("glp.hook_point '" + out.hook_point + "' is not supported: vectors are applied to the residual stream after the layer, "
                                 "a vector made for a pre-residual write does not transfer");
    }
    if (out.hook_point != GLP_HOOK_RESIDUAL) {
        throw std::runtime_error("glp.hook_point '" + out.hook_point + "' is not known");
    }

    std::string derived_at;
    if (file.get("glp.derived_at", derived_at) && derived_at != out.hook_point) {
        out.warnings.push_back("TRANSFERRED VECTOR: the directions were derived at '" + derived_at + "' but are applied at '" + out.hook_point + "'");
    }

    //
    // rank
    //

    uint32_t rank_u32 = 1;
    file.get("glp.rank", rank_u32);
    if (rank_u32 == 0 || rank_u32 > 4096) {
        throw std::runtime_error(string_format("glp.rank %u is not valid", rank_u32));
    }
    const int32_t rank = (int32_t) rank_u32;

    bool orthonormal = false;
    file.get("glp.orthonormal", orthonormal);
    if (rank > 1) {
        require_version("glp.rank > 1", version, 2);
        if (!orthonormal) {
            throw std::runtime_error("glp.rank > 1 requires glp.orthonormal = true");
        }
    }

    //
    // tensors
    //

    std::map<glp_coord, const float *> dirs;
    std::map<glp_coord, const float *> probes;
    std::set<int32_t> layers;
    int64_t width = -1;

    for (int64_t i = 0; i < gguf_get_n_tensors(file.gguf); ++i) {
        const std::string name = gguf_get_tensor_name(file.gguf, i);

        const size_t dot      = name.find('.');
        const std::string pfx = name.substr(0, dot);
        const bool is_probe   = pfx == "probe";
        int32_t layer = -1;
        int32_t dir   = -1;
        if (dot == std::string::npos || (!is_probe && pfx != "direction") || !parse_coord(name.substr(dot + 1), layer, dir) || dir == 0) {
            throw std::runtime_error("tensor name '" + name + "' is not valid");
        }
        dir = std::max(dir, 0);

        if (is_probe) {
            require_version("tensor 'probe.*'", version, 4);
            if (!is_project) {
                throw std::runtime_error("probe tensors require glp.mode = project");
            }
        }
        if (params.n_layer > 0 && layer >= params.n_layer) {
            throw std::runtime_error(string_format("tensor '%s' is outside of the %d layers of the model", name.c_str(), params.n_layer));
        }
        if (dir >= rank) {
            throw std::runtime_error(string_format("tensor '%s' is outside of glp.rank = %d", name.c_str(), rank));
        }

        const ggml_tensor * t = ggml_get_tensor(file.ctx, name.c_str());
        if (t == nullptr || t->data == nullptr) {
            throw std::runtime_error("tensor '" + name + "' has no data");
        }
        if (t->type != GGML_TYPE_F32) {
            throw std::runtime_error(string_format("tensor '%s' has type %s, expected f32", name.c_str(), ggml_type_name(t->type)));
        }
        if (ggml_n_dims(t) != 1) {
            throw std::runtime_error("tensor '" + name + "' is not 1-dimensional");
        }
        if (width < 0) {
            width = t->ne[0];
        } else if (t->ne[0] != width) {
            throw std::runtime_error(string_format("tensor '%s' has %lld values, the other tensors have %lld",
                    name.c_str(), (long long) t->ne[0], (long long) width));
        }

        const float * data = (const float *) t->data;
        if (!std::all_of(data, data + width, [](float v) { return std::isfinite(v); })) {
            throw std::runtime_error("tensor '" + name + "' has non-finite values");
        }
        if (is_probe && std::all_of(data, data + width, [](float v) { return v == 0.0f; })) {
            throw std::runtime_error("tensor '" + name + "' is all zero");
        }

        (is_probe ? probes : dirs)[{ layer, dir }] = data;
        if (!is_probe) {
            layers.insert(layer);
        }
    }

    if (dirs.empty()) {
        throw std::runtime_error("the file has no direction tensors");
    }
    for (int32_t layer : layers) {
        for (int32_t j = 0; j < rank; ++j) {
            if (dirs.find({ layer, j }) == dirs.end()) {
                throw std::runtime_error(string_format("layer %d has no direction %d (glp.rank = %d)", layer, j, rank));
            }
        }
    }
    if (!probes.empty()) {
        for (const auto & it : dirs) {
            if (probes.find(it.first) == probes.end()) {
                throw std::runtime_error(string_format("layer %d, direction %d has no probe: probes must cover all directions or none",
                        it.first.first, it.first.second));
            }
        }
        if (probes.size() != dirs.size()) {
            throw std::runtime_error("the file has probes without a matching direction");
        }
    }

    //
    // stream convention
    //

    std::string convention;
    const bool has_convention = file.get("glp.stream_convention", convention);
    if (!has_convention) {
        if (width != params.n_embd) {
            throw std::runtime_error(string_format("the vector width %lld is not the hidden size %d of the model and glp.stream_convention is missing",
                    (long long) width, params.n_embd));
        }
        if (params.n_streams > 1 && version >= 4) {
            throw std::runtime_error(string_format("glp.stream_convention is missing: a version %u file is ambiguous on a model with %d residual streams",
                    version, params.n_streams));
        }
        out.stream_convention = params.n_streams > 1 ? LLAMA_CVEC_STREAM_MEAN : LLAMA_CVEC_STREAM_SINGLE;
    } else if (convention == "single") {
        out.stream_convention = LLAMA_CVEC_STREAM_SINGLE;
    } else if (convention == "mean") {
        out.stream_convention = LLAMA_CVEC_STREAM_MEAN;
    } else if (convention == "per_stream") {
        out.stream_convention = LLAMA_CVEC_STREAM_PER_STREAM;
    } else if (convention == "concat") {
        out.stream_convention = LLAMA_CVEC_STREAM_CONCAT;
    } else {
        throw std::runtime_error("glp.stream_convention '" + convention + "' is not supported (single, mean, per_stream, concat)");
    }

    const int64_t width_expected = (int64_t) params.n_embd * (out.stream_convention == LLAMA_CVEC_STREAM_CONCAT ? params.n_streams : 1);
    if (width != width_expected) {
        throw std::runtime_error(string_format("the vector width is %lld, but %s needs %lld (hidden size %d, %d residual streams)",
                (long long) width, stream_convention_name(out.stream_convention), (long long) width_expected, params.n_embd, params.n_streams));
    }

    //
    // clamp
    //

    std::string clamp = "none";
    file.get("glp.clamp", clamp);
    if (clamp != "none" && clamp != "relu") {
        throw std::runtime_error("glp.clamp '" + clamp + "' is not supported (none, relu)");
    }
    const bool is_relu = clamp == "relu";
    if (is_relu && !is_project) {
        throw std::runtime_error("glp.clamp = relu requires glp.mode = project");
    }
    out.mode = !is_project ? LLAMA_CVEC_MODE_ADD : is_relu ? LLAMA_CVEC_MODE_PROJECT_POS : LLAMA_CVEC_MODE_PROJECT;

    std::string text;
    if (file.get("glp.orientation_margin", text)) {
        const glp_values margins = parse_layer_list("glp.orientation_margin", text, GLP_LIST_ROW, rank, layers);
        for (const auto & it : margins) {
            if (!(it.second > 0.0f)) {
                throw std::runtime_error(string_format("glp.orientation_margin of layer %d, direction %d is %g, it must be positive",
                        it.first.first, it.first.second, it.second));
            }
        }
        if (is_relu && margins.size() != dirs.size()) {
            out.warnings.push_back("glp.orientation_margin does not cover all directions, the sign of the others cannot be checked");
        }
    } else if (is_relu) {
        out.warnings.push_back("glp.clamp = relu without glp.orientation_margin: the sign of the directions cannot be checked");
    }

    float clamp_tau = 0.0f;
    glp_values taus;
    const bool has_clamp_tau  = file.get("glp.clamp_tau", clamp_tau);
    const bool has_layer_taus = file.get("glp.layer_taus", text);
    if (has_layer_taus) {
        taus = parse_layer_list("glp.layer_taus", text, GLP_LIST_BOTH, rank, layers);
    }
    if (has_clamp_tau || has_layer_taus) {
        if (!is_project) {
            throw std::runtime_error("glp.clamp_tau and glp.layer_taus require glp.mode = project");
        }
        if (clamp_tau < 0.0f || std::any_of(taus.begin(), taus.end(), [](const auto & it) { return it.second < 0.0f; })) {
            throw std::runtime_error("glp.clamp_tau and glp.layer_taus must not be negative");
        }
        if (!is_relu) {
            out.warnings.push_back("glp.clamp_tau and glp.layer_taus have no effect without glp.clamp = relu");
        }
    }

    //
    // alpha and scales
    //

    float alpha_default = 1.0f;
    file.get("glp.alpha_default", alpha_default);
    out.alpha = params.alpha_explicit ? params.alpha : alpha_default;
    if (!std::isfinite(out.alpha)) {
        throw std::runtime_error("the strength is not finite");
    }

    std::vector<float> dir_scales(rank, 1.0f);
    if (file.get("glp.dir_scales", text)) {
        const std::vector<std::string> items = split_list(text);
        if (items.size() != (size_t) rank) {
            throw std::runtime_error(string_format("glp.dir_scales has %zu values, expected %d", items.size(), rank));
        }
        for (int32_t j = 0; j < rank; ++j) {
            dir_scales[j] = parse_float("glp.dir_scales", items[j]);
        }
    }

    glp_values layer_scales;
    if (file.get("glp.layer_scales", text)) {
        layer_scales = parse_layer_list("glp.layer_scales", text, GLP_LIST_LAYER, rank, layers);
    }

    //
    // biases
    //

    glp_values biases;
    if (file.get("glp.layer_biases", text)) {
        if (!is_project) {
            throw std::runtime_error("glp.layer_biases requires glp.mode = project");
        }
        biases = parse_layer_list("glp.layer_biases", text, GLP_LIST_ROW, rank, layers);
        for (const auto & it : biases) {
            for (int32_t j = 0; j < rank; ++j) {
                if (biases.find({ it.first.first, j }) == biases.end()) {
                    throw std::runtime_error(string_format("glp.layer_biases has no value for layer %d, direction %d", it.first.first, j));
                }
            }
        }
    }

    //
    // hashes
    //

    // std::map iterates in (layer, direction) order, which is the canonical order
    const size_t n_bytes_row = (size_t) width * sizeof(float);
    sha256_hasher hash_content;
    sha256_hasher hash_probes;
    for (const auto & it : dirs) {
        hash_content.update(it.second, n_bytes_row);
    }
    for (const auto & it : probes) {
        hash_content.update(it.second, n_bytes_row);
        hash_probes.update(it.second, n_bytes_row);
    }
    out.content_sha256 = hash_content.finish();

    auto check_hash = [&](const char * key, const std::string & actual) {
        std::string expected;
        if (!file.get(key, expected)) {
            return;
        }
        std::transform(expected.begin(), expected.end(), expected.begin(), [](char c) { return c >= 'A' && c <= 'F' ? (char) (c - 'A' + 'a') : c; });
        if (expected != actual) {
            throw std::runtime_error(string_format("%s is %s, but the tensors hash to %s", key, expected.c_str(), actual.c_str()));
        }
    };
    if (file.has("glp.probe_sha256") && probes.empty()) {
        throw std::runtime_error("glp.probe_sha256 is present but the file has no probe tensors");
    }
    check_hash("glp.content_sha256", out.content_sha256);
    if (!probes.empty()) {
        check_hash("glp.probe_sha256", hash_probes.finish());
    }

    //
    // dense arrays
    //

    out.width   = (int32_t) width;
    out.n_dir   = rank;
    out.n_layer = params.n_layer > 0 ? params.n_layer : *layers.rbegin() + 1;

    const size_t stride = (size_t) width * (size_t) rank;
    const size_t n_rows = (size_t) out.n_layer * (size_t) rank;
    out.directions.assign((size_t) out.n_layer * stride, 0.0f);
    out.alphas.assign(n_rows, 0.0f);
    out.layer_mask.assign(out.n_layer, 0);
    if (!probes.empty()) {
        out.probes.assign((size_t) out.n_layer * stride, 0.0f);
    }
    if (!biases.empty() || (is_relu && (has_clamp_tau || has_layer_taus))) {
        out.biases.assign(n_rows, 0.0f);
    }

    for (const auto & it : dirs) {
        const int32_t layer = it.first.first;
        const int32_t j     = it.first.second;
        const size_t  row   = (size_t) layer * rank + j;

        out.layer_mask[layer] = 1;
        std::memcpy(out.directions.data() + row * width, it.second, n_bytes_row);
        if (!probes.empty()) {
            std::memcpy(out.probes.data() + row * width, probes.at(it.first), n_bytes_row);
        }

        const auto scale = layer_scales.find({ layer, 0 });
        out.alphas[row] = (float) ((double) out.alpha * dir_scales[j] * (scale == layer_scales.end() ? 1.0f : scale->second));
        if (!std::isfinite(out.alphas[row])) {
            throw std::runtime_error(string_format("the strength of layer %d, direction %d is not finite", layer, j));
        }

        if (!out.biases.empty()) {
            const auto bias = biases.find(it.first);
            const auto tau  = taus.find(it.first);
            double value = bias == biases.end() ? 0.0 : bias->second;
            if (is_relu) {
                value += tau == taus.end() ? clamp_tau : tau->second;
            }
            out.biases[row] = (float) value;
            if (!std::isfinite(out.biases[row])) {
                throw std::runtime_error(string_format("the bias of layer %d, direction %d is not finite", layer, j));
            }
        }
    }

    //
    // basis checks
    //

    if (rank > 1 || is_project) {
        for (int32_t layer : layers) {
            const float * v = out.directions.data() + (size_t) layer * stride;
            if (rank == 1) {
                const double norm = std::sqrt(dot_f64(v, v, out.width));
                if (!(std::fabs(norm - 1.0) <= GLP_TOLERANCE)) {
                    throw std::runtime_error(string_format("the direction of layer %d is not a unit vector (norm %g)", layer, norm));
                }
            } else {
                const double error = max_identity_error(v, v, out.width, rank);
                if (!(error <= GLP_TOLERANCE)) {
                    throw std::runtime_error(string_format("the directions of layer %d are not orthonormal (error %g)", layer, error));
                }
            }
            if (probes.empty()) {
                continue;
            }
            const float * w = out.probes.data() + (size_t) layer * stride;
            const double error = max_identity_error(w, v, out.width, rank);
            if (!(error <= GLP_TOLERANCE)) {
                throw std::runtime_error(string_format("the probes of layer %d are not biorthogonal to the directions (error %g)", layer, error));
            }
            for (int32_t j = 0; j < rank; ++j) {
                const double norm = std::sqrt(dot_f64(w + (size_t) j * width, w + (size_t) j * width, out.width));
                if (norm > GLP_PROBE_NORM_WARN) {
                    out.warnings.push_back(string_format("the probe of layer %d, direction %d has a large norm (%.2f), it amplifies noise", layer, j, norm));
                }
            }
        }
    }

    //
    // layer range
    //

    out.il_start = std::max(params.layer_start, 0);
    out.il_end   = params.layer_end < 0 ? out.n_layer - 1 : std::min(params.layer_end, out.n_layer - 1);
    if (out.il_start > out.il_end) {
        throw std::runtime_error(string_format("the layer range %d to %d is empty", params.layer_start, params.layer_end));
    }

    int32_t n_in_range = 0;
    for (int32_t layer : layers) {
        if (layer < out.il_start || layer > out.il_end) {
            continue;
        }
        n_in_range++;
        const float * a = out.alphas.data() + (size_t) layer * rank;
        out.n_active += std::any_of(a, a + rank, [](float v) { return v != 0.0f; }) ? 1 : 0;
    }
    if (n_in_range < (int32_t) layers.size()) {
        out.warnings.push_back(string_format("the layer range %d to %d leaves out %d of the %zu layers in the file",
                out.il_start, out.il_end, (int32_t) layers.size() - n_in_range, layers.size()));
    }

    //
    // cache salt
    //

    // the content hash does not cover the layer numbers
    std::ostringstream salt;
    salt.imbue(std::locale::classic());
    salt.precision(9);
    salt << "mode=" << mode << ";clamp=" << clamp << ";streams=" << stream_convention_name(out.stream_convention)
         << ";width=" << width << ";rank=" << rank << ";layers=";
    for (int32_t layer : layers) {
        salt << layer << ',';
    }
    salt << ";range=" << out.il_start << '-' << out.il_end << ";alpha=" << out.alpha;
    append_values(salt, "dir_scales", dir_scales);
    auto append_map = [&](const char * name, const glp_values & values) {
        salt << ';' << name << '=';
        for (const auto & it : values) {
            salt << it.first.first << '.' << it.first.second << ':' << it.second << ',';
        }
    };
    append_map("layer_scales", layer_scales);
    append_map("layer_biases", biases);
    salt << ";clamp_tau=" << clamp_tau;
    append_map("layer_taus", taus);

    const std::string salt_text = salt.str();
    out.cache_salt = "glp:" + out.content_sha256 + ":" + common_glp_sha256(salt_text.data(), salt_text.size());
}

} // namespace

std::string common_glp_sha256(const void * data, size_t size) {
    sha256_hasher hash;
    hash.update(data, size);
    return hash.finish();
}

bool common_glp_is_glp_file(const std::string & fname) {
    const gguf_file file(fname, false);
    if (file.gguf == nullptr) {
        return false;
    }
    for (int64_t i = 0; i < gguf_get_n_kv(file.gguf); ++i) {
        if (std::strncmp(gguf_get_key(file.gguf, i), "glp.", 4) == 0) {
            return true;
        }
    }
    return false;
}

bool common_glp_load(const std::string & fname, const common_glp_load_params & params, common_glp_data & out, std::string & err) {
    common_glp_data data;
    try {
        glp_load(fname, params, data);
    } catch (const std::exception & e) {
        err = "GLP file '" + fname + "' refused: " + e.what();
        return false;
    }
    out = std::move(data);
    return true;
}

bool common_glp_load_set(
        const std::vector<common_control_vector_load_info> & infos,
        enum llama_cvec_mode native_mode,
        const common_glp_load_params & params,
        common_glp_data & out,
        std::string & err) {
    if (infos.empty()) {
        err = "no control vector files";
        return false;
    }

    auto params_for = [&](const common_control_vector_load_info & info) {
        common_glp_load_params p = params;
        p.alpha_explicit = info.scale_explicit;
        p.alpha          = info.strength;
        return p;
    };

    if (infos.size() == 1) {
        return common_glp_load(infos[0].fname, params_for(infos[0]), out, err);
    }

    if (params.n_layer <= 0) {
        err = "the layer count of the model is unknown";
        return false;
    }

    // one additive direction per layer that holds the sum of all files
    common_glp_data sum;
    std::string salts;

    for (const auto & info : infos) {
        common_glp_data cur;
        if (common_glp_is_glp_file(info.fname)) {
            if (!common_glp_load(info.fname, params_for(info), cur, err)) {
                return false;
            }
            if (cur.mode != LLAMA_CVEC_MODE_ADD) {
                err = "GLP file '" + info.fname + "' refused: a projection cannot be combined with another control vector";
                return false;
            }
        } else {
            if (native_mode != LLAMA_CVEC_MODE_ADD) {
                err = "control vector '" + info.fname + "' is used as a projection and cannot be combined with a GLP file";
                return false;
            }
            const auto native = common_control_vector_load({ info }, params.n_layer, LLAMA_CVEC_MODE_ADD);
            if (native.n_embd != params.n_embd) {
                err = "failed to load control vector '" + info.fname + "' for hidden size " + std::to_string(params.n_embd);
                return false;
            }
            cur.stream_convention = LLAMA_CVEC_STREAM_PER_STREAM;
            cur.width    = native.n_embd;
            cur.n_dir    = 1;
            cur.n_layer  = params.n_layer;
            cur.il_start = std::max(params.layer_start, 0);
            cur.il_end   = params.layer_end < 0 ? params.n_layer - 1 : std::min(params.layer_end, params.n_layer - 1);
            cur.directions.assign((size_t) cur.n_layer * cur.width, 0.0f);
            cur.alphas.assign(cur.n_layer, 1.0f);
            cur.layer_mask.assign(cur.n_layer, 0);
            // the native data starts at layer 1, a file may name layer n_layer, which is never applied
            for (int32_t il = 1; il < cur.n_layer && (size_t) il * cur.width <= native.data.size(); ++il) {
                std::memcpy(cur.directions.data() + (size_t) il * cur.width, native.data.data() + (size_t) (il - 1) * cur.width, cur.width * sizeof(float));
                cur.layer_mask[il] = 1;
            }
            cur.cache_salt = "native:" + common_glp_sha256(native.data.data(), native.data.size() * sizeof(float));
        }

        // the same vector is added to every stream
        if (cur.stream_convention == LLAMA_CVEC_STREAM_MEAN || params.n_streams == 1) {
            cur.stream_convention = LLAMA_CVEC_STREAM_PER_STREAM;
        }

        if (sum.n_layer == 0) {
            sum.mode              = LLAMA_CVEC_MODE_ADD;
            sum.stream_convention = cur.stream_convention;
            sum.width             = cur.width;
            sum.n_dir             = 1;
            sum.n_layer           = cur.n_layer;
            sum.il_start          = cur.il_start;
            sum.il_end            = cur.il_end;
            sum.directions.assign((size_t) sum.n_layer * sum.width, 0.0f);
            sum.alphas.assign(sum.n_layer, 0.0f);
            sum.layer_mask.assign(sum.n_layer, 0);
        } else if (cur.width != sum.width || cur.stream_convention != sum.stream_convention) {
            err = "control vector '" + info.fname + "' uses another stream convention than the files before it";
            return false;
        }

        for (int32_t il = 0; il < sum.n_layer; ++il) {
            if (!cur.layer_mask[il]) {
                continue;
            }
            float * dst = sum.directions.data() + (size_t) il * sum.width;
            for (int32_t j = 0; j < cur.n_dir; ++j) {
                const float   alpha = cur.alphas[(size_t) il * cur.n_dir + j];
                const float * src   = cur.directions.data() + ((size_t) il * cur.n_dir + j) * cur.width;
                if (alpha == 0.0f) {
                    continue;
                }
                sum.layer_mask[il] = 1;
                sum.alphas[il]     = 1.0f;
                for (int32_t i = 0; i < sum.width; ++i) {
                    dst[i] += alpha * src[i];
                }
            }
        }

        salts += cur.cache_salt + ";";
        sum.warnings.insert(sum.warnings.end(), cur.warnings.begin(), cur.warnings.end());
    }

    for (int32_t il = sum.il_start; il <= sum.il_end; ++il) {
        sum.n_active += sum.layer_mask[il];
    }
    salts += "range=" + std::to_string(sum.il_start) + "-" + std::to_string(sum.il_end);
    sum.content_sha256 = common_glp_sha256(sum.directions.data(), sum.directions.size() * sizeof(float));
    sum.cache_salt     = "glp-sum:" + sum.content_sha256 + ":" + common_glp_sha256(salts.data(), salts.size());

    out = std::move(sum);
    return true;
}

bool common_glp_apply(struct llama_context * ctx, const common_glp_data & data) {
    for (const auto & warning : data.warnings) {
        LOG_WRN("glp: %s\n", warning.c_str());
    }

    if (data.n_active == 0) {
        LOG_INF("%s", "glp: the strength is 0 for all selected layers, nothing is applied\n");
        return llama_set_adapter_cvec_glp(ctx, nullptr) == 0;
    }

    llama_cvec_glp_params params = {};
    params.directions        = data.directions.data();
    params.probes            = data.probes.empty() ? nullptr : data.probes.data();
    params.alphas            = data.alphas.data();
    params.biases            = data.biases.empty() ? nullptr : data.biases.data();
    params.layer_mask        = data.layer_mask.data();
    params.width             = data.width;
    params.n_dir             = data.n_dir;
    params.n_layer           = data.n_layer;
    params.il_start          = data.il_start;
    params.il_end            = data.il_end;
    params.mode              = data.mode;
    params.stream_convention = data.stream_convention;

    if (llama_set_adapter_cvec_glp(ctx, &params) != 0) {
        return false;
    }

    LOG_INF("glp: applied to %d layers (version %u, mode %s%s%s, rank %d, alpha %g, streams %s)\n",
            data.n_active, data.spec_version, data.mode == LLAMA_CVEC_MODE_ADD ? "add" : "project",
            data.mode == LLAMA_CVEC_MODE_PROJECT_POS ? " + relu" : "", data.probes.empty() ? "" : " + probes",
            data.n_dir, data.alpha, stream_convention_name(data.stream_convention));

    return true;
}
